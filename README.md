<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B: writes 205 and reads up to 5,397 tokens per second, first token after 163 ms; Qwen4 35B-A3B: writes 298 and reads up to 7,126 tokens per second, first token after 136 ms; Muse Glimmer 1.5 30B: writes 165 and reads up to 1,603 tokens per second, first token after 162 ms; Qwen3.8-Flash-Next: writes 90 and reads up to 3,260 tokens per second, first token after 496 ms; DeepSeek V4.1 Flash: writes 48 and reads up to 2,176 tokens per second, first token after 854 ms">
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.6.1-257de0" alt="Version 0.6.1"></a>
  <a href="docs/HARDWARE.md"><img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%202%20and%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3; RDNA 2 and 4 experimental"></a>
  <a href="docs/HARDWARE.md#ram-and-system"><img src="https://img.shields.io/badge/OS-Windows%2011%20%7C%20Linux-0078D4" alt="Windows 11 and Linux"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
</p>

<p align="center">
  <b><a href="#getting-started">Getting started</a></b> ·
  <a href="#models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#will-it-run-on-my-pc">Hardware</a> ·
  <a href="#documentation">Documentation</a>
</p>

Pyroclast runs large AI models on your own PC with one AMD Radeon card. It is written from scratch in Rust, with its own GPU code for every
model it supports. You use it on a page in your browser: get a model there, start it, chat, and watch what it does. Chat apps and coding tools connect to it as they would to OpenAI,
except that nothing leaves your computer.

<p align="center">
  <a href="docs/USAGE.md#page-in-the-browser"><img src="docs/img/page-status.png" width="880" alt="The Status page of Pyroclast with 4-bit Qwen4 at work: reading 5,879 and writing 433 tokens per second in total, four agents with their speeds, graphs of the last minute, what limits the speed, the load of the PC and what fills the graphics memory"></a><br>
  <sub>Version 0.6.1 with 4-bit Qwen4 and four agents at once on an RX 7900 XTX. <a href="docs/USAGE.md#page-in-the-browser">More about the page</a></sub>
</p>

**New in 0.6.1:** this page, [several agents at once](docs/USAGE.md#several-agents-at-once), and any finetune of three model families. [What else changed](CHANGELOG.md#061---2026-12-26)

> [!NOTE]
> **Testers wanted:** the page on Linux, where it has not been tried yet; [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](docs/bench-results/2026-12-23-experts-on-ssd/README.md) and an SSD, and
> [4-bit Qwen4 with 32 GB](docs/bench-results/2026-12-22-table-on-ssd/README.md) and a 12 or 16 GB card, both only measured by limiting a bigger PC ([tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/29));
> and the [RX 6000 series](docs/HARDWARE.md#testing-on-an-rx-6000).

## Models

| Model | File size | Needs | Longest chat | Option |
| --- | ---: | --- | ---: | --- |
| **[NemoChonk Nano 95B](docs/MODELS.md#nemochonk-nano-95b)** | 50 GiB | 47 GiB of RAM, or 32 GB and an SSD | 1,048,576 tokens | `--model nemochonk` |
| **[Qwen4 35B-A3B, 3-bit](docs/MODELS.md#qwen4-35b-a3b)** 🆕 | 29 GiB | 29 GiB of RAM, or 32 GB and an SSD | 675,840 tokens | `--model qwen4-3bit` |
| **[Qwen4 35B-A3B, 4-bit](docs/MODELS.md#qwen4-35b-a3b)** | 34 GiB | 34 GiB of RAM, or 32 GB and an SSD | 671,744 tokens | `--model qwen4-4bit` |
| **[Qwen4 35B-A3B, 8-bit](docs/MODELS.md#qwen4-35b-a3b)** | 58 GiB | 53 GiB of RAM, or 32 GB and an SSD | 602,112 tokens | `--model qwen4` |
| **[Qwen4 35B-A3B Unbound](docs/MODELS.md#qwen4-35b-a3b-unbound)** 🆕 | 34 GiB | 31 GiB of RAM, or 32 GB and an SSD | 577,536 tokens | `--model qwen4-unbound` |
| **[Muse Glimmer 1.5 30B](docs/MODELS.md#muse-glimmer-15-30b)** 🆕 | 19 GiB | a 24 GB card | 80,000 tokens or more | `--model muse` |
| **[Muse Glimmer 1.5 30B, INT4](docs/MODELS.md#the-int4-files)** 🆕 | 15 GiB | a 24 GB card, or 20 GB (simulated) | 369,664 tokens, about 57,000 with 20 GB | `--model muse-int4` |
| **[Muse Glimmer 1.5 30B, 3-bit](docs/MODELS.md#the-3-bit-file)** 🆕 | 12 GiB | a 16 GB card | 761,856 tokens, about 127,000 with 16 GB | `--model muse-3bit` |
| **[Qwen3.8-Flash-Next](docs/MODELS.md#qwen38-flash-next)** 🆕 | 107 GiB | 96 GB of RAM, a 24 GB card and an SSD | 262,144 tokens | `--model flash-next` |
| **[DeepSeek V4.1 Flash, 2-bit](docs/MODELS.md#deepseek-v41-flash)** 🆕 | 241 GiB | 96 GB of RAM, a 24 GB card and a fast SSD | 1,048,576 tokens | `--model deepseek` |

All of them read pictures, call tools, answer in JSON and think before they answer, if you want. These files are tested. Finetunes and other files of NemoChonk, Qwen4 and Muse Glimmer
run too, if Pyroclast knows their format: the page checks that before a download. [More about the models](docs/MODELS.md). The longest chat is what fitted on a card with 24 GB; `--ctx` sets another length.

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-dark.svg">
  <img src="docs/img/models-light.svg" width="880" alt="Pyroclast against another engine. NemoChonk Nano 95B against Valinor: writes 205 instead of 154 tokens per second, reads 5,001 instead of 2,588. Qwen4 35B-A3B, 4-bit against Avalon: writes 298 instead of 157 tokens per second, reads 6,631 instead of 3,987. Qwen4 35B-A3B, 8-bit against Avalon: writes 203 instead of 122 tokens per second, reads 6,095 instead of 4,068. Qwen4 35B-A3B, 3-bit against Avalon: writes 305 instead of 169 tokens per second, reads 6,691 instead of 5,321. Muse Glimmer 1.5 30B, 4-bit against Avalon: writes 165 instead of 84 tokens per second, reads 1,572 instead of 1,090. Muse Glimmer 1.5 30B, 3-bit against Avalon: writes 240 instead of 107 tokens per second, reads 1,502 instead of 1,074. Qwen3.8-Flash-Next, 4-bit against Avalon: writes 90 instead of 69 tokens per second, reads 2,716 instead of 2,022. DeepSeek V4.1 Flash, 2-bit, not compared: writes 48 tokens per second, reads 1,549.">
</picture>

Reading speed depends on the length of the prompt, and the lead shrinks with longer ones: with Qwen4 in 8 bits, the two engines are about equal at 32K tokens.
Pyroclast itself no longer slows down with long prompts of Qwen4: [130,000 tokens are read as fast as 32,000](docs/bench-results/2026-12-22-long-prompts/README.md).
One quick run each, so small differences mean nothing. Avalon cannot run DeepSeek V4.1 Flash, so there is no comparison for it.

**Writing code:** where a coding tool shows files and the model repeats parts of them, 0.5.5 is [7 to 21% faster than 0.5.3](docs/bench-results/2026-12-23-copies/README.md#with-version-055).

**[All numbers](docs/BENCHMARKS.md)** · [NemoChonk](docs/benchmarks/nemochonk.md) · [Qwen4](docs/benchmarks/qwen4.md) · [Muse Glimmer](docs/benchmarks/muse.md) · [Qwen3.8-Flash-Next](docs/benchmarks/flash-next.md) · [DeepSeek](docs/benchmarks/deepseek.md) · [from version to version](docs/benchmarks/versions.md)

## Will it run on my PC?

| | Graphics card | Processor | System |
| --- | --- | --- | --- |
| ✅ **Tested**, some with [certain models only](docs/HARDWARE.md#graphics-cards) | RX 7900 XTX, RX 7900 XT, RX 7800 XT, RX 9070 XT, RX 9060 XT, RX 6800 XT | Ryzen 9 9950X3D and 5950X, Ryzen 7 5700X, 5800X3D and 7700 | Windows 11, Windows 10 (one report), Linux (the page not yet) |
| 🟡 **Should work** | other RX 7000 and Radeon PRO W7000 | any other with AVX2 | |
| 🧪 **Experimental** | other RX 6000 from the RX 6600 up, other RX 9000, graphics inside Ryzen processors | | |
| ❌ **No** | RX 6500 XT, RX 6400, RX 5000 and older, NVIDIA, Intel | without AVX2, ARM | macOS |

Building it needs ROCm 10.2. On Windows, running it needs only a current graphics driver. [Every card, processor and memory size in detail](docs/HARDWARE.md)

## Getting started

For Windows. On Linux, follow [Pyroclast on Linux](docs/LINUX-PORT.md#building-and-running).

**1. Make a folder** `AI` with ROCm 10.2 for Windows in `AI\rocm-10.2`. If you have installed ROCm already, skip that: `HIP_PATH`, which its installer sets, is enough.

**2. Build Pyroclast.** You need [Rust](https://rustup.rs). In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
```

**3. Double-click `open-pyroclast.bat`.** The page opens in your browser and leads through the rest: it checks your PC, shows which models fit, downloads the one you
choose and starts it. Close programs that use a lot of graphics memory first.

**4. Use it:** in the page's own chat, or connect your app to `http://127.0.0.1:8083/v1`, with any API key.

[More about the page](docs/USAGE.md#page-in-the-browser) · [set up opencode](docs/USAGE.md#opencode) · [several agents at once](docs/USAGE.md#several-agents-at-once) · [API](docs/USAGE.md#api)

<details>
<summary><b>Without the page, from the command line</b></summary>
<br>

[Download a model](docs/MODELS.md#folders) into `AI\models`, then:

```powershell
target\release\pyroclast.exe probe               # does the graphics card work as expected?
target\release\pyroclast.exe serve --model muse   # start a model
```

And from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

[All start options](docs/USAGE.md#start-options)

</details>

## Good to know

- **Speed never costs quality.** Pyroclast skips nothing, and with Qwen4 it stays closer to a full-precision calculation than Avalon and Strata:
  [the numbers](docs/QUALITY.md). It guesses ahead, but keeps only what the model would have written anyway.
- **Long chats continue at once.** Only what is new gets read, and several chats stay ready in RAM.
- **Private.** Only programs on your own PC can connect, unless you [open it to your network](docs/USAGE.md#start-options).
- **One model, one graphics card.** Answers come one after another, or [several at once](docs/USAGE.md#several-agents-at-once) with `--slots`.
- **Not offered:** video, sound, embeddings, links to pictures, passwords.

## Documentation

| | |
| --- | --- |
| [Models](docs/MODELS.md) | downloads, folders, formats, pictures |
| [Hardware](docs/HARDWARE.md) | graphics cards, processors, memory |
| [Using it](docs/USAGE.md) | the page, opencode, start options, API |
| [Benchmarks](docs/BENCHMARKS.md) | every number and how it was measured |
| [Quality](docs/QUALITY.md) | how exactly it calculates, against Avalon and Strata |
| [How it works](docs/HOW-IT-WORKS.md) | why it is fast |
| [Linux](docs/LINUX-PORT.md) | setup and test results |
| [For developers](docs/DEVELOPMENT.md) | source code, tests, tools |
| [Changelog](CHANGELOG.md) | what each version brought |

## License and credits

Free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a paid product or service is not allowed.
The model files have their own licenses.

Thanks to Mistral AI, Qwen, Meta and DeepSeek for the models; AtomicChat, Unsloth, nokeep labs and ISTA-DASLab for the GGUF files; GGZ14 for BetterBench; chaples55 for Valinor (before: Avalon-TP)
and its published numbers; and freriadoc for Avalon. The Linux version is the work of [tanc](https://github.com/tanc);
[tuukka-miettinen](https://github.com/tuukka-miettinen), [noctrex](https://github.com/noctrex) and [kpolo528491](https://github.com/kpolo528491) contributed code.
