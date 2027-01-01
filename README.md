# Blender Sequential Modeling

A skill for [OpenCode](https://opencode.ai) that lets an AI model, even a cheap one, build realistic 3D models in Blender from real reference photos.

Version 3.9, release candidate 18. Older versions are tagged [`v3.9-rc17`](https://github.com/m8than/blender-sequential-modeling/tree/v3.9-rc17) and [`v3.8`](https://github.com/m8than/blender-sequential-modeling/tree/v3.8).

New in release candidate 18: every build is checked for parts that cut through each other. The check was tested on finished models and small test scenes, but no complete model has been built with it yet.

![A brass blowlamp built with this skill, seen from three sides](examples/blowlamp.jpg)

*Built with release candidate 17 by DeepSeek V4.1 Flash in about three hours for just under $1. One part was corrected afterwards by another AI model, Claude: the strap at the front cut through the burner's flange and nozzle, and is now one piece of sheet metal as on the real lamp. The new check finds that fault, but does not repair it by itself. Known faults that are left: the handles are too thick, end beside their bracket instead of in it, and one cuts into the valve.*

## How it works

1. **Photos first.** It searches for photos of one exact real thing and looks up its real size.
2. **Measured shapes.** It takes outlines, sizes and colours from the main photo instead of guessing them.
3. **One part at a time.** Each part is its own Python script with at most four rounds. The best round is kept, not the last one.
4. **Every build is checked.** The kit compares the model with the photo and lists loose parts, parts that cut through each other, wrong sizes and wrong materials.
5. **Quick drafts, full quality at the end.** Builds in between are rendered in a fast, simpler quality to save time and keep the PC usable.
6. **A critic at the end.** A second agent sees only the pictures, lists the worst faults, and judges again after the fixes.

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

The blowlamp was modelled after five photos by R. Henrik Nilsson, "Circa 1940s Radius Ltd No 48 half pint kerosene blowtorch made in Sweden", [view 1](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_1.jpg), [view 2](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_2.jpg), [view 3](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_3.jpg), [view 4](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_4.jpg), [view 5](https://commons.wikimedia.org/wiki/File:Circa_1940s_Radius_Ltd_No_48_half_pint_kerosene_blowtorch_made_in_Sweden_view_5.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Surface colours were taken from view 1: small areas were cropped, evened out and turned into materials.
