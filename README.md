# Blender Sequential Modeling

A skill for [OpenCode](https://opencode.ai) that lets an AI model, even a cheap one, build realistic 3D models in Blender from real reference photos.

Version 3.8

![A brass blowlamp built with this skill, front and far side](examples/blowlamp.jpg)

*Built by DeepSeek V4.1 Flash without any help, in about two hours for just under $1. Left: its best side. Right: the far side, where a handle is wrongly stuck to the tank.*

## How it works

1. **Photos first.** It searches for photos of one exact real thing and looks up its real size.
2. **Measured shapes.** It takes outlines, sizes and colours from the main photo instead of guessing them.
3. **One part at a time.** Each part is its own Python script with at most four rounds. The best round is kept, not the last one.
4. **Every build is checked.** The kit compares the model with the photo and lists loose parts, wrong sizes and wrong materials.
5. **A critic at the end.** A second agent sees only the pictures, lists the worst faults, and judges again after the fixes.

The result is a `.blend` file, final pictures and the scripts that build the model.

## What you need

- OpenCode with a model that can look at pictures and use tools
- Blender (used with 5.3)
- The [Blender MCP server and add-on](https://projects.blender.org/lab/blender_mcp) from Blender Lab, set up in OpenCode under the name `blender`
- Python 3.10 or newer for the installer

Only used on Windows 11 so far. macOS and Linux are untested.

It was developed with a small launcher that gives every OpenCode session its own Blender in the background. That launcher is not part of this repository. With the standard server, all sessions share one Blender, so build one model at a time.

## Install

```
git clone https://github.com/m8than/blender-sequential-modeling
cd blender-sequential-modeling
python install.py --vision
```

Then restart OpenCode and ask for a model, for example: *"Make a realistic old brass blowlamp in Blender."*

- `--vision` adds the picture helper that cuts objects out of any photo. It downloads two image models: BiRefNet lite (MIT) and Depth Anything V2 small (Apache 2.0). Without it, only photos with a plain background work well.
- `--force` replaces an installed version and keeps the old one as a backup.
- Do not copy the `skill` folder by hand: the installer fills in the full paths that the guide needs.

## What it cannot do well yet

- **Complicated joints.** Handles, brackets and straps may end in the air or look stuck on.
- **Animals.** Fur on the photo side can look good. Heads, feet and the far side often do not.
- **The side the photo does not show** is plainer than the side it does.
- It is slow: a model takes about two to three hours.

## Photos and copyright

The kit can put the colours of a reference photo onto the model. Check the licence of the photos in the project's `refs` folder before you publish a model, and credit the photographers.

## Contents

| Path | What it is |
| --- | --- |
| `skill/SKILL.md` | the guide the AI follows |
| `skill/references/` | recipes and the critic's instructions |
| `skill/scripts/modelkit.py` | the modelling kit that runs inside Blender |
| `skill/scripts/vision.py` | the picture helper |
| `install.py` | the installer |

## Credits

The blowlamp was modelled after, and takes surface colours from, [Circa 1940s Radius Ltd No 48 half pint kerosene blowtorch made in Sweden view 3](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_3.jpg) by R. Henrik Nilsson, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photo was cropped, evened out and projected onto a 3D model.