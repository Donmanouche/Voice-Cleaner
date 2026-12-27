# Voice Cleaner

Voice Cleaner removes **background noise** and **room echo** from voice recordings and live sound. It runs on Linux as
a standalone program and as a **VST3** and **CLAP** plugin.

![Voice Cleaner removing room echo and noise at the same time](shots/screenshot.png)

> **You need your own listening models.** The trained networks are not included in this repository or its releases.
> Voice Cleaner reads them from your own copy of *Waves Clarity Vx* (noise) and / or *Clarity Vx DeReverb* (echo).
> **One of the two is enough:** the other part is then simply off. See [Listening models](#listening-models).

## Features

- **Remove room echo:** three listening models (Dialogue 1, Dialogue 2, Singing 1), a Presence control that brings back
  the brightness of the voice, and four analysis / result modes from linked stereo to mono.
- **Remove noise:** three listening models (Broad 1, Broad 2, and Broad ECO for slower computers), single or double
  analysis, and stereo width.
- Live graphs show the sound and what is being removed.
- Presets, undo / redo, and A/B settings to compare two versions.
- Switch between the cleaned and the original sound at any time.

The two parts run in a row: echo first, then noise.

### Standalone program

- Opens common audio files, or a file dropped on the window, and saves the cleaned result as a WAV file.
- Cleans a live microphone.
- Has a built-in example recording to try things out.
- Can clean files from the command line.

### Plugins

- One plugin, "Voice Cleaner", in mono or stereo, with the same controls. All of them can be automated.
- Works from 44.1 to 96 kHz. At other rates the sound passes through unchanged.
- Delay: 5120 samples at 48 kHz (about 107 ms). It is reported to the host, which lines the tracks up.

## Install

Download the files from the [v0.1 release](https://github.com/Donmanouche/Voice-Cleaner/releases/tag/v0.1). They are built for
64-bit x86 on Ubuntu 24.04, and need glibc 2.39 or newer.

**Plugins, Debian / Ubuntu package** (installs VST3 and CLAP for all users):

```bash
sudo apt install ./voice-cleaner-plugins_0.1.0_amd64.deb
```

**Plugins, by hand:** unpack the plugin archive, then copy `Voice Cleaner.vst3` to `~/.vst3` and `Voice Cleaner.clap` to
`~/.clap`.

**Standalone program:** unpack the standalone archive and start `voice-cleaner`.

## Listening models

| Part | Waves plugin | Models |
|---|---|---|
| Remove noise | Clarity Vx | Broad 1, Broad 2, Broad ECO |
| Remove room echo | Clarity Vx DeReverb | Dialogue 1, Dialogue 2, Singing 1 |

Voice Cleaner first looks for a Waves folder in the usual places inside Wine (`~/.wine`, `WINEPREFIX`, Bottles). If it
finds the models there, you have nothing to do. Otherwise:

1. Click **Choose listening models…** at the top right.
2. On the line of the plugin you own, click **Choose folder…** or **Choose zip…**.
3. Choose one of these. You don't need to pick individual files, Voice Cleaner searches the folders inside:
   - your `Waves` folder, on Windows usually `C:\Program Files (x86)\Waves`;
   - its `Data` folder, or only `Data/Clarity Vx` or `Data/Clarity Vx DeReverb`;
   - a zip of any of them.

If you own both plugins, they can be in one place or in two different ones. The program and the plugins share the choice
and remember it. Keep the folder or zip where it is, as the models are read from there each time.

## Command line

```bash
voice-cleaner recording.wav
```

```bash
voice-cleaner clean in.wav out.wav reverb=70 noise=100 --models /path/to/plugins.zip
```

If the models are in two places, use `--models` twice.

The settings for `clean` are `reverb`, `reverb-model`, `mode`, `presence`, `noise`, `noise-model`, `double` and `width`.

## Build from source

You need a recent Rust toolchain, and the development files for ALSA, X11 / XCB and OpenGL.

```bash
./make-plugins.sh
```

This puts the program and both plugins in `dist/`. To make the Debian package from them:

```bash
./make-deb.sh
```

## How it works

The sound is cut into short overlapping frames and split into its frequencies. A trained network listens to them and
estimates how much of each frequency is voice. The rest is turned down, and the frames are put back together.

## Checks

```bash
cargo test
```

Some tests need the models. They run when `VC_MODELS` names a folder or zip with both plugins, `VC_NOISE` one with only
Clarity Vx, and `VC_ECHO` one with only Clarity Vx DeReverb.

The example recording is synthetic: [assets/make-example.py](assets/make-example.py) makes it with eSpeak NG.

## License

Voice Cleaner is free software under the [GNU General Public License, version 3](LICENSE).

This is an independent project. It is not affiliated with or endorsed by Waves Audio. *Waves*, *Clarity Vx* and
*Clarity Vx DeReverb* are names of their respective owner, used here only to say which models the program can read. No
files from those products are included, and you need your own licensed copy.
