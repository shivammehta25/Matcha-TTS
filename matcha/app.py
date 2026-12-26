import os
import tempfile
import threading
import time
from argparse import Namespace

import gradio as gr
import matplotlib
import soundfile as sf
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from matcha.cli import (
    MODEL_LABELS,
    MODEL_SPECS,
    ModelSpec,
    get_device,
    load_matcha_by_name,
    load_vocoder_by_name,
    process_text,
    to_waveform,
)
from matcha.utils.utils import plot_tensor, save_figure_to_numpy

_DEFAULT_SPEC = next(iter(MODEL_SPECS.values()))

args = Namespace(
    cpu=False,
    model=_DEFAULT_SPEC.matcha,
    vocoder=_DEFAULT_SPEC.vocoder,
    spk=_DEFAULT_SPEC.default_spk,
)


RADIO_OPTIONS: dict[str, ModelSpec] = {MODEL_LABELS[name]: spec for name, spec in MODEL_SPECS.items()}

device = get_device(args)


class ModelManager:
    """Lazily load and cache each model/vocoder pair on demand."""

    def __init__(self, device, **hub_kwargs):
        self.device = device
        self._hub_kwargs = hub_kwargs
        self._cache = {}
        self._lock = threading.Lock()

    def get(self, model_name, vocoder_name):
        key = (model_name, vocoder_name)
        with self._lock:
            if key not in self._cache:
                matcha = load_matcha_by_name(model_name, self.device, **self._hub_kwargs)
                vocoder, denoiser = load_vocoder_by_name(vocoder_name, self.device, **self._hub_kwargs)
                self._cache[key] = (matcha, vocoder, denoiser)
            return self._cache[key]


MODEL_MANAGER = ModelManager(device)


def load_model(model_name, vocoder_name):
    return MODEL_MANAGER.get(model_name, vocoder_name)


def load_model_ui(model_type, textbox):
    spec = RADIO_OPTIONS[model_type]

    if spec.spk_range is None:
        spk_slider = gr.update(visible=False, value=spec.default_spk)
        single_speaker_examples = gr.update(visible=True)
        multi_speaker_examples = gr.update(visible=False)
    else:
        spk_slider = gr.update(
            visible=True,
            value=spec.default_spk,
            minimum=spec.spk_range[0],
            maximum=spec.spk_range[-1],
        )
        single_speaker_examples = gr.update(visible=False)
        multi_speaker_examples = gr.update(visible=True)
    length_scale = gr.update(value=spec.speaking_rate)

    return (
        textbox,
        gr.update(interactive=True),
        spk_slider,
        single_speaker_examples,
        multi_speaker_examples,
        length_scale,
    )


RTF_PLACEHOLDER = "⚡ RTF will appear here…"
PHONES_PLACEHOLDER = "Phonetised text will appear here…"


def placeholder_mel():
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.imshow(
        np.full((80, 160), 0.9),
        aspect="auto",
        origin="lower",
        interpolation="none",
        cmap="gray",
        vmin=0,
        vmax=1,
        extent=(0, 1, 0, 80),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 80)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.5,
        0.5,
        "Mel spectrogram will appear here",
        ha="center",
        va="center",
        color="#334155",
        fontsize=14,
        transform=ax.transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 4},
    )
    fig.tight_layout()
    data = save_figure_to_numpy(fig)
    plt.close(fig)
    return data


def reset_outputs():
    return "", None, placeholder_mel(), RTF_PLACEHOLDER


@torch.inference_mode()
def process_text_gradio(text):
    output = process_text(1, text, device)
    return output["x_phones"][1::2], output["x"], output["x_lengths"]


@torch.inference_mode()
def synthesise_mel(text, text_length, n_timesteps, temperature, length_scale, spk, model_type=None):
    if model_type is None:
        model_type = next(iter(RADIO_OPTIONS))
    spec = RADIO_OPTIONS[model_type]
    model, vocoder, denoiser = MODEL_MANAGER.get(spec.matcha, spec.vocoder)
    spk = (
        torch.tensor([spk], device=device, dtype=torch.long)
        if spec.spk_range is not None and spk is not None and spk >= 0
        else None
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = model.synthesise(
        text,
        text_length,
        n_timesteps=n_timesteps,
        temperature=temperature,
        spks=spk,
        length_scale=length_scale,
    )
    output["waveform"] = to_waveform(output["mel"], vocoder, denoiser)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    duration = output["waveform"].numel() / 22050
    rtf = elapsed / duration if duration > 0 else float("nan")
    rtf_text = f"⚡ RTF **{rtf:.3f}×** — {duration:.1f} s of audio generated in {elapsed:.2f} s"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
        sf.write(fp.name, output["waveform"], 22050, "PCM_24")

    return fp.name, plot_tensor(output["mel"].squeeze().cpu().numpy()), rtf_text


def multispeaker_example_cacher(text, n_timesteps, mel_temp, length_scale, spk):
    phones, text, text_lengths = process_text_gradio(text)
    audio, mel_spectrogram, rtf_text = synthesise_mel(
        text, text_lengths, n_timesteps, mel_temp, length_scale, spk, "Multi Speaker (VCTK)"
    )
    return phones, audio, mel_spectrogram, rtf_text


def ljspeech_example_cacher(text, n_timesteps, mel_temp, length_scale):
    phones, text, text_lengths = process_text_gradio(text)
    audio, mel_spectrogram, rtf_text = synthesise_mel(
        text, text_lengths, n_timesteps, mel_temp, length_scale, None, "Single Speaker (LJ Speech)"
    )
    return phones, audio, mel_spectrogram, rtf_text


def create_demo():
    description = """### [Shivam Mehta](https://www.kth.se/profile/smehta), [Ruibo Tu](https://www.kth.se/profile/ruibo), [Jonas Beskow](https://www.kth.se/profile/beskow), [Éva Székely](https://www.kth.se/profile/szekely), and [Gustav Eje Henter](https://people.kth.se/~ghe/)
    We propose 🍵 Matcha-TTS, a new approach to non-autoregressive neural TTS, that uses conditional flow matching (similar to rectified flows) to speed up ODE-based speech synthesis. Our method:


    * Is probabilistic
    * Has compact memory footprint
    * Sounds highly natural
    * Is very fast to synthesise from


    Check out our [demo page](https://shivammehta25.github.io/Matcha-TTS). Read our [arXiv preprint for more details](https://arxiv.org/abs/2309.03199).
    Code is available in our [GitHub repository](https://github.com/shivammehta25/Matcha-TTS), along with pre-trained models.
    ### [▶ Watch the Matcha-TTS video on YouTube](https://www.youtube.com/watch?v=xmvJkz3bqw0)

    Examples are available at the bottom of the page.
    """

    # Soft's default font is Montserrat, a wide geometric display face that
    # reads poorly for UI text at small sizes. Use Inter instead; the
    # system fallbacks keep the app readable if Google Fonts is unreachable.
    theme = gr.themes.Soft(
        primary_hue="indigo",
        neutral_hue="slate",
        font=(
            gr.themes.GoogleFont("Inter", weights=(400, 500, 600, 700)),
            "ui-sans-serif",
            "system-ui",
            "sans-serif",
        ),
    )
    css = """
    :root {
        --body-background-fill: #f8fafc;
        --background-fill-primary: #ffffff;
        --background-fill-secondary: #ffffff;
        --block-background-fill: #ffffff;
        --panel-background-fill: #ffffff;
        --input-background-fill: #f8fafc;
        --border-color-primary: #e2e8f0;
        --body-text-color: #0f172a;
        --body-text-color-subdued: #64748b;
        --button-primary-background-fill: #4f46e5;
        --button-primary-background-fill-hover: #4338ca;
        --matcha-hero-start: #eef2ff;
        --matcha-hero-end: #f0fdfa;
        --matcha-hero-title: #3730a3;
        --matcha-hero-text: #57534e;
        --matcha-hero-border: #c7d2fe;
        --matcha-panel-bg: #ffffff;
        --matcha-panel-border: #e2e8f0;
    }
    .matcha-hero {
        display: flex;
        align-items: center;
        gap: 16px;
        padding: 24px;
        margin-bottom: 16px;
        border: 1px solid var(--matcha-hero-border);
        border-radius: 20px;
        background: linear-gradient(135deg, var(--matcha-hero-start), var(--matcha-hero-end));
    }
    .matcha-hero-icon { font-size: 42px; }
    .matcha-hero h1 { color: var(--matcha-hero-title); margin: 0 0 6px; }
    .matcha-hero p { color: var(--matcha-hero-text); margin: 0; }
    .matcha-main-grid { flex-direction: row; gap: 16px; align-items: flex-start; }
    .matcha-input-column, .matcha-output-column { min-width: 0; }
    .matcha-input-column { flex: 7 1 0; }
    .matcha-output-column { flex: 5 1 0; }
    .matcha-output-grid { flex-direction: column; gap: 12px; align-items: stretch; }
    .matcha-panel {
        background: var(--matcha-panel-bg);
        border: 1px solid var(--matcha-panel-border);
        border-radius: 18px;
        padding: 12px 16px 16px;
    }
    .matcha-panel .styler { background: transparent; }
    .matcha-generate { width: 100%; margin-top: 12px; }
    .matcha-about-grid { align-items: flex-start; gap: 20px; }
    .matcha-about-info, .matcha-about-preview { min-width: 0; }
    .matcha-about-preview { display: flex; justify-content: center; }
    .matcha-about-preview .matcha-video { flex: 0 0 auto; }
    .matcha-video {
        position: relative;
        width: 100%;
        max-width: 720px;
        aspect-ratio: 16 / 9;
        margin: 12px 0;
        border-radius: 12px;
        background: var(--input-background-fill);
    }
    .matcha-video-fallback {
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 24px;
        color: var(--body-text-color-subdued);
        text-align: center;
    }
    .matcha-video iframe {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        border: 0;
        border-radius: 12px;
        background: transparent;
    }
    @media (max-width: 900px) {
        .matcha-main-grid { flex-direction: column; }
        .matcha-input-column, .matcha-output-column { flex: 1 1 auto; width: 100%; }
        .matcha-about-grid { flex-direction: column; }
        .matcha-about-info, .matcha-about-preview { width: 100%; }
    }
    @media (prefers-color-scheme: dark) {
        .matcha-hero {
            --matcha-hero-start: #1e1b4b;
            --matcha-hero-end: #0f172a;
            --matcha-hero-title: #c7d2fe;
            --matcha-hero-text: #cbd5e1;
            --matcha-hero-border: #334155;
        }
        .matcha-panel {
            --matcha-panel-bg: #1e293b;
            --matcha-panel-border: #334155;
        }
    }
    """

    with gr.Blocks(title="🍵 Matcha-TTS", theme=theme, css=css) as demo:
        processed_text = gr.State(value=None)
        processed_text_len = gr.State(value=None)

        with gr.Group(elem_classes=["matcha-panel", "matcha-about"]):
            with gr.Row(elem_classes=["matcha-about-grid"]):
                with gr.Column(scale=3, elem_classes=["matcha-about-info"]):
                    gr.HTML(
                        """
                        <div class="matcha-hero">
                            <div class="matcha-hero-icon">🍵</div>
                            <div>
                                <h1>Matcha-TTS</h1>
                                <p>Fast, natural speech synthesis with conditional flow matching.</p>
                            </div>
                        </div>
                        """
                    )
                    gr.Markdown("## About Matcha-TTS")
                    gr.Markdown(description)
                with gr.Column(scale=2, elem_classes=["matcha-about-preview"]):
                    gr.HTML(
                        """
                        <div class="matcha-video">
                            <div class="matcha-video-fallback">
                                <span>Video preview unavailable — use the YouTube link above.</span>
                            </div>
                            <iframe
                                src="https://www.youtube.com/embed/xmvJkz3bqw0"
                                title="Matcha-TTS YouTube video"
                                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                                allowfullscreen
                            ></iframe>
                        </div>
                        """
                    )
                    gr.Markdown(
                        """
                        ### Resources

                        * [Demo page](https://shivammehta25.github.io/Matcha-TTS)
                        * [arXiv preprint](https://arxiv.org/abs/2309.03199)
                        * [GitHub repository](https://github.com/shivammehta25/Matcha-TTS)
                        """
                    )

        radio_options = list(RADIO_OPTIONS.keys())
        with gr.Row(elem_classes=["matcha-main-grid"]):
            with gr.Column(scale=7, elem_classes=["matcha-input-column"]):
                with gr.Group(elem_classes=["matcha-panel"]):
                    gr.Markdown("## Create speech")
                    text = gr.Textbox(
                        value="",
                        lines=4,
                        label="Text to synthesise",
                        placeholder="Type or paste text here...",
                    )
                    model_type = gr.Radio(
                        radio_options,
                        value=radio_options[0],
                        label="Voice model",
                        interactive=True,
                        container=False,
                    )
                    default_spec = next(iter(RADIO_OPTIONS.values()))
                    assert default_spec.spk_range is not None
                    spk_slider = gr.Slider(
                        minimum=default_spec.spk_range[0],
                        maximum=default_spec.spk_range[-1],
                        step=1,
                        value=default_spec.default_spk,
                        label="Speaker ID",
                        interactive=True,
                    )
                    with gr.Accordion("Generation settings", open=True):
                        with gr.Column():
                            n_timesteps = gr.Slider(
                                label="Number of ODE steps",
                                minimum=1,
                                maximum=100,
                                step=1,
                                value=10,
                                interactive=True,
                            )
                            length_scale = gr.Slider(
                                label="Length scale (Speaking rate)",
                                minimum=0.5,
                                maximum=1.5,
                                step=0.05,
                                value=1.0,
                                interactive=True,
                            )
                            mel_temp = gr.Slider(
                                label="Sampling temperature",
                                minimum=0.00,
                                maximum=2.001,
                                step=0.16675,
                                value=0.667,
                                interactive=True,
                            )
                    synth_btn = gr.Button("Synthesise", variant="primary", size="lg", elem_classes=["matcha-generate"])
            with gr.Column(scale=5, elem_classes=["matcha-output-column"]):
                with gr.Group(elem_classes=["matcha-panel", "matcha-output"]):
                    gr.Markdown("## Output")
                    phonetised_text = gr.Textbox(
                        interactive=False,
                        label="Phonetised text",
                        lines=1,
                        max_lines=4,
                        placeholder=PHONES_PLACEHOLDER,
                    )
                    rtf_display = gr.Markdown(RTF_PLACEHOLDER)
                    with gr.Row(elem_classes=["matcha-output-grid"]):
                        audio = gr.Audio(interactive=False, label="Audio", scale=1)
                        mel_spectrogram = gr.Image(
                            interactive=False,
                            label="mel spectrogram",
                            height=240,
                            scale=1,
                            value=placeholder_mel(),
                        )

        lj_spec = MODEL_SPECS["matcha_ljspeech"]
        multi_spec = MODEL_SPECS["matcha_vctk"]
        with gr.Accordion("Examples", open=True, elem_classes=["matcha-panel"]):
            gr.Markdown(
                "Click an example to synthesise it with these settings. "
                "The first click for a voice model loads that model."
            )
            with gr.Row(visible=False) as example_row_lj_speech:
                gr.Examples(
                    examples=[
                        [
                            "We propose Matcha-TTS, a new approach to non-autoregressive neural TTS, that uses conditional flow matching (similar to rectified flows) to speed up O D E-based speech synthesis.",
                            50,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The Secret Service believed that it was very doubtful that any President would ride regularly in a vehicle with a fixed top, even though transparent.",
                            2,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The Secret Service believed that it was very doubtful that any President would ride regularly in a vehicle with a fixed top, even though transparent.",
                            4,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The Secret Service believed that it was very doubtful that any President would ride regularly in a vehicle with a fixed top, even though transparent.",
                            10,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The Secret Service believed that it was very doubtful that any President would ride regularly in a vehicle with a fixed top, even though transparent.",
                            50,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The narrative of these events is based largely on the recollections of the participants.",
                            10,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                        [
                            "The jury did not believe him, and the verdict was for the defendants.",
                            10,
                            0.677,
                            lj_spec.speaking_rate,
                        ],
                    ],
                    fn=ljspeech_example_cacher,
                    inputs=[text, n_timesteps, mel_temp, length_scale],
                    outputs=[phonetised_text, audio, mel_spectrogram, rtf_display],
                    cache_examples=True,
                    cache_mode="lazy",
                    examples_per_page=100,
                    label="Single Speaker Examples",
                )

            with gr.Row() as example_row_multispeaker:
                gr.Examples(
                    examples=[
                        [
                            "Hello everyone! I am speaker 0 and I am here to tell you that Matcha-TTS is amazing!",
                            10,
                            0.677,
                            multi_spec.speaking_rate,
                            0,
                        ],
                        [
                            "Hello everyone! I am speaker 16 and I am here to tell you that Matcha-TTS is amazing!",
                            10,
                            0.677,
                            multi_spec.speaking_rate,
                            16,
                        ],
                        [
                            "Hello everyone! I am speaker 44 and I am here to tell you that Matcha-TTS is amazing!",
                            50,
                            0.677,
                            multi_spec.speaking_rate,
                            44,
                        ],
                        [
                            "Hello everyone! I am speaker 45 and I am here to tell you that Matcha-TTS is amazing!",
                            50,
                            0.677,
                            multi_spec.speaking_rate,
                            45,
                        ],
                        [
                            "Hello everyone! I am speaker 58 and I am here to tell you that Matcha-TTS is amazing!",
                            4,
                            0.677,
                            multi_spec.speaking_rate,
                            58,
                        ],
                    ],
                    fn=multispeaker_example_cacher,
                    inputs=[text, n_timesteps, mel_temp, length_scale, spk_slider],
                    outputs=[phonetised_text, audio, mel_spectrogram, rtf_display],
                    cache_examples=True,
                    cache_mode="lazy",
                    examples_per_page=100,
                    label="Multi Speaker Examples",
                )

        model_type.change(lambda x: gr.update(interactive=False), inputs=[synth_btn], outputs=[synth_btn]).then(
            load_model_ui,
            inputs=[model_type, text],
            outputs=[text, synth_btn, spk_slider, example_row_lj_speech, example_row_multispeaker, length_scale],
        ).then(
            fn=reset_outputs,
            outputs=[phonetised_text, audio, mel_spectrogram, rtf_display],
        )

        synth_btn.click(
            fn=process_text_gradio,
            inputs=[
                text,
            ],
            outputs=[phonetised_text, processed_text, processed_text_len],
            api_name="matcha_tts",
            queue=True,
        ).then(
            fn=synthesise_mel,
            inputs=[
                processed_text,
                processed_text_len,
                n_timesteps,
                mel_temp,
                length_scale,
                spk_slider,
                model_type,
            ],
            outputs=[audio, mel_spectrogram, rtf_display],
        )

        return demo.queue()


def main():
    demo = create_demo()
    share = os.environ.get("MATCHA_SHARE", "").lower() in {"1", "true", "yes"}
    demo.launch(
        share=share,
        server_name=os.environ.get("MATCHA_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
    )


if __name__ == "__main__":
    main()
