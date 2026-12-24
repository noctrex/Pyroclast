<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B: writes 196 and reads up to 5,295 tokens per second, first token after 169 ms; Qwen4 35B-A3B: writes 298 and reads up to 7,126 tokens per second, first token after 136 ms; Muse Glimmer 1.5 30B: writes 171 and reads up to 1,500 tokens per second, first token after 162 ms; Qwen3.8-Flash-Next: writes 90 and reads up to 3,260 tokens per second, first token after 496 ms; DeepSeek V4.1 Flash in 2 bits: writes 47 and reads up to 1,878 tokens per second, first token after 863 ms">
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.5.9-257de0" alt="Version 0.5.9"></a>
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

> [!NOTE]
> **New, and in need of testers:** [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](docs/bench-results/2026-12-23-experts-on-ssd/README.md) and an SSD, so far only measured by limiting a bigger PC. Also 4-bit Qwen4 on [PCs with 32 GB of RAM](docs/bench-results/2026-12-22-table-on-ssd/README.md) and a card with 12 GB or more. It works on [an RX 7900 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/29); 12 and 16 GB were only measured by limiting a bigger PC
> ([tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/29)), and experimental support for the [RX 6000 series](docs/HARDWARE.md#testing-on-an-rx-6000).

Pyroclast runs large AI models on your own PC with one AMD Radeon card. It is written from scratch in Rust, with its own GPU code for every
model it supports. Chat apps and coding tools connect to it as they would to OpenAI, except that nothing leaves your computer.

## Models

| Model | File size | Needs | Longest chat | Option |
| --- | ---: | --- | ---: | --- |
| **[NemoChonk Nano 95B](docs/MODELS.md#nemochonk-nano-95b)** | 50 GiB | 47 GiB of RAM, or 32 GB and an SSD | 1,048,576 tokens | `--model nemochonk` |
| **[Qwen4 35B-A3B, 3-bit](docs/MODELS.md#qwen4-35b-a3b)** 🆕 | 29 GiB | 29 GiB of RAM, or 32 GB and an SSD | 675,840 tokens | `--model qwen4-3bit` |
| **[Qwen4 35B-A3B, 4-bit](docs/MODELS.md#qwen4-35b-a3b)** | 34 GiB | 34 GiB of RAM, or 32 GB and an SSD | 671,744 tokens | `--model qwen4-4bit` |
| **[Qwen4 35B-A3B, 8-bit](docs/MODELS.md#qwen4-35b-a3b)** | 58 GiB | 53 GiB of RAM, or 32 GB and an SSD | 602,112 tokens | `--model qwen4` |
| **[Qwen4 35B-A3B Unbound](docs/MODELS.md#qwen4-35b-a3b-unbound)** 🆕 | 34 GiB | 31 GiB of RAM, or 32 GB and an SSD | 577,536 tokens | `--model qwen4-unbound` |
| **[Muse Glimmer 1.5 30B](docs/MODELS.md#muse-glimmer-15-30b)** 🆕 | 19 GiB | a 24 GB card | 80,000 tokens or more | `--model muse` |
| **[Muse Glimmer 1.5 30B, INT4](docs/MODELS.md#the-int4-files)** 🆕 | 15 GiB | a 24 GB card, or 20 GB (simulated) | 378,880 tokens, about 56,000 with 20 GB | `--model muse-int4` |
| **[Qwen3.8-Flash-Next](docs/MODELS.md#qwen38-flash-next)** 🆕 | 107 GiB | 96 GB of RAM, a 24 GB card and an SSD | 262,144 tokens | `--model flash-next` |
| **[DeepSeek V4.1 Flash, 2-bit](docs/MODELS.md#deepseek-v41-flash)** 🆕 | 241 GiB | 96 GB of RAM, a 24 GB card and a fast SSD | 1,048,576 tokens | `--model deepseek` |

All of them read pictures, call tools, answer in JSON and think before they answer, if you want. Only these files work;
[the models page](docs/MODELS.md) has the download commands. The longest chat is what fitted on a card with 24 GB; `--ctx` sets another length.

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-dark.svg">
  <img src="docs/img/models-light.svg" width="880" alt="Pyroclast against another engine. NemoChonk Nano 95B against Avalon-TP: writes 196 instead of 110 tokens per second, reads 5,013 instead of 1,448. Qwen4 35B-A3B, 4-bit against Avalon: writes 298 instead of 157 tokens per second, reads 6,631 instead of 3,987. Qwen4 35B-A3B, 8-bit against Avalon: writes 203 instead of 122 tokens per second, reads 6,095 instead of 4,068. Qwen4 35B-A3B, 3-bit against Avalon: writes 305 instead of 169 tokens per second, reads 6,691 instead of 5,321. Muse Glimmer 1.5 30B against Avalon: writes 171 instead of 84 tokens per second, reads 1,453 instead of 1,090. Qwen3.8-Flash-Next against Avalon: writes 90 instead of 69 tokens per second, reads 2,716 instead of 2,022. Not compared with another engine: DeepSeek V4.1 Flash, 2-bit, writes 47 and reads 1,394.">
</picture>

Reading speed depends on the length of the prompt, and the lead shrinks with longer ones: with Qwen4 in 8 bits, the two engines are about equal at 32K tokens.
Pyroclast itself no longer slows down with long prompts of Qwen4: [130,000 tokens are read as fast as 32,000](docs/bench-results/2026-12-22-long-prompts/README.md).
One quick run each, so small differences mean nothing. Avalon cannot run DeepSeek V4.1 Flash, so there is no comparison for it.

**Writing code:** where a coding tool shows files and the model repeats parts of them, 0.5.5 is [7 to 21% faster than 0.5.3](docs/bench-results/2026-12-23-copies/README.md#with-version-055).

**[All numbers](docs/BENCHMARKS.md)** · [NemoChonk](docs/benchmarks/nemochonk.md) · [Qwen4](docs/benchmarks/qwen4.md) · [Muse Glimmer](docs/benchmarks/muse.md) · [Qwen3.8-Flash-Next](docs/benchmarks/flash-next.md) · [DeepSeek](docs/benchmarks/deepseek.md) · [from version to version](docs/benchmarks/versions.md)

## Will it run on my PC?

| | Graphics card | Processor | System |
| --- | --- | --- | --- |
| ✅ **Tested** | RX 7900 XTX, RX 7900 XT (4-bit Qwen4), RX 6800 XT (NemoChonk and 4-bit Qwen4) | Ryzen 9 9950X3D and 5950X, Ryzen 7 5700X, 5800X3D and 7700 | Windows 11, Windows 10 (one report), Linux (not Muse Glimmer yet) |
| 🟡 **Should work** | other RX 7000 and Radeon PRO W7000 | any other with AVX2 | |
| 🧪 **Experimental** | other RX 6000 from the RX 6600 up, RX 9000, graphics inside Ryzen processors | | |
| ❌ **No** | RX 6500 XT, RX 6400, RX 5000 and older, NVIDIA, Intel | without AVX2, ARM | macOS |

You also need ROCm 10.2. [Every card, processor and memory size in detail](docs/HARDWARE.md)

## Getting started

For Windows. On Linux, get a model as in step 2, then follow [Pyroclast on Linux](docs/LINUX-PORT.md).

**1. Make a folder** `AI` with ROCm 10.2 for Windows in `AI\rocm-10.2`.

**2. Download a model** into `AI\models`: [commands for each model](docs/MODELS.md#folders).

**3. Build Pyroclast.** You need [Rust](https://rustup.rs). In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
target\release\pyroclast.exe probe      # does the graphics card work as expected?
```

**4. Start it,** with the model you have. Close programs that use a lot of graphics memory first.

```powershell
target\release\pyroclast.exe serve --model muse
```

**5. Connect your app** to `http://127.0.0.1:8083/v1`, with any API key. Or try it from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

[Set up opencode](docs/USAGE.md#opencode) · [start options](docs/USAGE.md#start-options) · [API](docs/USAGE.md#api)

## Good to know

- **Speed never costs quality.** Pyroclast skips nothing, and with Qwen4 it stays closer to a full-precision calculation than Avalon and Strata:
  [the numbers](docs/QUALITY.md). It guesses ahead, but keeps only what the model would have written anyway.
- **Long chats continue at once.** Only what is new gets read, and several chats stay ready in RAM.
- **Private.** Only programs on your own PC can connect, unless you [open it to your network](docs/USAGE.md#start-options).
- **One at a time.** One model, one graphics card and one answer; further requests wait their turn.
- **Not offered:** video, sound, embeddings, links to pictures, passwords.

## Documentation

| | |
| --- | --- |
| [Models](docs/MODELS.md) | downloads, folders, formats, pictures |
| [Hardware](docs/HARDWARE.md) | graphics cards, processors, memory |
| [Using it](docs/USAGE.md) | opencode, start options, API |
| [Benchmarks](docs/BENCHMARKS.md) | every number and how it was measured |
| [Quality](docs/QUALITY.md) | how exactly it calculates, against Avalon and Strata |
| [How it works](docs/HOW-IT-WORKS.md) | why it is fast |
| [Linux](docs/LINUX-PORT.md) | setup and test results |
| [For developers](docs/DEVELOPMENT.md) | source code, tests, tools |
| [Changelog](CHANGELOG.md) | what each version brought |

## License and credits

Free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a paid product or service is not allowed.
The model files have their own licenses.

Thanks to Mistral AI, Qwen, Meta and DeepSeek for the models; AtomicChat, Unsloth, nokeep labs and ISTA-DASLab for the GGUF files; GGZ14 for BetterBench; chaples55 for Avalon-TP
and its published numbers; and freriadoc for Avalon. The Linux version is the work of [tanc](https://github.com/tanc);
[tuukka-miettinen](https://github.com/tuukka-miettinen), [noctrex](https://github.com/noctrex) and [kpolo528491](https://github.com/kpolo528491) contributed code.
