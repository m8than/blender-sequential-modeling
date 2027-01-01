---
name: Blender Sequential Modeling
description: Use for ANY request to create, build, model, improve or fix a 3D model, object, prop, character, vehicle, weapon prop, building or scene in Blender. This is the default Blender skill. Measures real reference photos, then builds the model part by part in one Blender, one agent, with at most 4 rounds per part, and has one critic judge the whole model at the end. Load it before the first Blender tool call.
---

# Blender Sequential Modeling

Models are built from Python scripts with a kit called `modelkit`. You never send loose `bpy` snippets to a live scene.
Every build runs the scripts in an empty scene, checks them, compares them with a reference photo, renders pictures and saves a `.blend`.

Four things make a model look real. Skipping any of them gives an ugly toy:

1. **Measured shapes.** Take the real outline from the photo with `follow` and `cutout`, read the rest off a metric grid. Never invent proportions from memory.
2. **One part at a time.** Each part gets its own file and its own close-up reviews. Finish one, then start the next.
3. **Few, big fixes.** A part gets 4 rounds. Each round fixes the biggest faults. Endless small tweaks make parts lumpy and overdone.
4. **The best round wins, not the last one.** The kit keeps every round. Go back when a change made it worse.

**The kit is a floor, not a ceiling.** It handles bevels, materials, light, cameras and checks. The shapes are your job.
Parts made only of plain `box`, `cyl` and `ball` calls look like toys. Prefer `trace` with `follow`, `head`, `body` with `fit`, `skin`, `lathe` and `cut`.

**You do all the work yourself, in this session.** Do not start subagents to build parts: each one opens another Blender and fills the PC's memory.
The only subagent is the critic in step 7.

**This guide knows no subject and no material by heart.** There are no ready-made shapes, materials or typical sizes to pick from. Everything comes from the real thing: look it up, measure it on the photo, describe what you see.
Names in CAPITALS and in <angle brackets> are places for YOUR numbers. Never take over a number from an example.

## Calling the kit

Run this inside `execute`. Change only the last line. Use forward slashes and full paths.

```js
return await tools.blender.execute_blender_code({ code: `
import sys
sys.path.insert(0, "{{SKILL_DIR}}/scripts")
import modelkit as mk
result = mk.build("C:/full/path/project/main.py")
` })
```

| Last line | What it does |
| --- | --- |
| `result = mk.refs(["<maker and model>", "<model> side view", "<model> detail"], "C:/.../project/refs")` | downloads reference photos and makes a numbered sheet. Search terms of 2-3 words, or direct image URLs. Museum photos come with `real_size`; `mk.refs(["vam:<number>"], ...)` loads all photos of one such object, `"vam:<words>"` searches only the museum |
| `result = mk.grid("C:/.../refs/<photo>.jpg", view="front", size=<real width in m>)` | draws a metric grid over a photo |
| `result = mk.grid("C:/.../project", crop=(LEFT, BOTTOM, RIGHT, TOP))` | same, zoomed to one part, using `reference()` from common.py. Also returns the measured outline |
| `result = mk.pick("C:/.../project")` | **compares all photos found so far** and shows the best twelve side by side, with their faults: choose the main photo from this picture |
| `result = mk.swatch("C:/.../project", crop=(LEFT, BOTTOM, RIGHT, TOP))` | **measures a surface**: colours, direction of its structure, and a picture of the photo piece beside test balls made of exactly that surface. For other photos: `mk.swatch("C:/.../refs/<photo>.jpg", box=(x0, y0, x1, y1), width=<real width of that piece in m>)` |
| `result = mk.grid("C:/.../refs/<photo>.jpg", pixels=True)` | rulers in photo pixels, to read points for `angle()`. `box=(x0, y0, x1, y1)` zooms in |
| `result = mk.grid("C:/.../project", photo=1)` | check picture of the first `angle()` photo. With `y=-0.10` (or `x=`, `z=`): that flat side of the object straightened, with a metric grid. Works before anything is built if `spec(size=...)` has all three numbers and stands above `angle()` (rough, about 5 %), exactly after the first build of `main.py` |
| `result = mk.build("C:/.../project/main.py")` | builds everything. Options: `close=["Name"]`, `final=True`, `export="glb"` |
| `result = mk.build("C:/.../project/parts/NAME.py", close=["NAME_Body"], context=["NEIGHBOUR"])` | builds one part alone. `context` also loads neighbours to test the fit |
| `result = mk.shot("C:/.../project/main.py", az=180, el=10)` | one extra picture of the last build from any side: az 90 = right, 180 = back, `el=-40` = from below; `close="Name"` fills the frame, `margin=3` = more air around it, `alone=True` hides everything else, `final=True` = final quality. The same view again: the older picture stays as `before` |
| `result = mk.keep("C:/.../project/parts/NAME.py", 2)` | puts round 2 of a part back. With `main.py` it puts the whole project back |

- `"ok": false` means a script crashed: read `error`, `file`, `line`, `signature`, fix that line, rebuild. Crashes do not use up a round.
- `face_image` (only with `head`): your measurements drawn on the photo. Green rings must sit on the eyes, red on the nose, blue on the ear tips, yellow bars on crown and chin. Correct the numbers first; nothing else repairs a misread face.
- `outline_match_percent` for things with fur stays at 80-92, because hair stands out. Do not chase it there; look at the pictures.
- `sticks_out`: parts that reach past the outline of the photo. Nothing real does, so this is always a mistake, also in the build of a single part. `outline_errors` names the part to blame. The same line in two builds running = the shape was typed by eye: do what `outline_cure` says instead of changing numbers.
- **`move_parts`** (`move_parts_angle` from an angled photo): the kit compared the edges of every part with the edges in the photo. "NAME: the photo shows it 19 mm to -x" = add exactly that `dx`, `dz` to its position, together with everything that sits on it (holes, seams, buckle). `move_image` shows it: red = where the part is, green = where the photo has it. Green does not lie on that very part in the photo? Then ignore that line. Do it before any other detail: a strap, button or dial a centimetre off is what makes a good model look wrong, and it is printed a second time beside itself.
  Do not follow it for a part that you deliberately built differently from the photo.
- `ENDS IN THE AIR` under `warnings`: a leg, rail or strap stops just beside the part it belongs in. Real joints go into each other: lengthen it.
- `BARELY HELD`, `GAP`: a part touches its neighbour only on a tiny spot, or stands a hair beside it. From one side it looks right, from the next one it hangs in the air. Look at that joint in a close photo from the side, then let the part run into its neighbour at full thickness or build what joins them. Several parts that are ONE piece in reality (a carved end on its shaft, a cast foot on its body): one `skin`, `lathe` or `mesh` through all of them, not two solids put against each other.
- `CLIPPING`: a part runs through a solid neighbour and comes out again, like a strap through the rim of a disc. Everyone sees it at once. Look at the spot in a close photo, then change the points of the thinner part near there so that it lies ON the other one or passes beside it; the line gives the way and the distance. Build again until the line is gone. It may stay only if you have seen the slot, notch or lap joint in the photo; then cut that slot with `cut()`.
- `angle_image`, `angle_match_percent`, `angle_errors` (only with `angle()`): the model seen by the camera of that photo, and which part sticks out or falls short by how many mm.
- `outline_errors` says where the shape is off and by how many mm. `gaps` lists places where you look through the model but not through the photo, or the other way round.
  `colour_fixes` says which hex value to change to. `notes` says what the kit changed or could not do. Read and follow all four.
  Ignore `colour_fixes` for anything the user wants in another colour than the photo.
- `material_errors` = a part lies where the photo shows another material (wood on metal, rubber on glass). It says how far. **Open `material_image`: red = this part covers something that is another material in the photo.** Shorten the part to the green area and lengthen its neighbour, until the list is empty. Do this before you call the critic. It is measured, not a matter of light: never explain it away as shadow, and never switch `photo` off to silence it.
- The colour you write is the colour you get: `mat` already takes out the light that lies on every surface. So type the hex that `mk.swatch` or `colour_fixes` gives, never a darker one "to be safe", and leave `ior` alone.
- **Something is printed on a surface twice** (a strap beside the modelled strap, a handle on the board behind it)? The photo is right and your part is in the wrong place: move the part onto it. Then the print under it disappears.
- `photo_unused` = a dull part lies on the main photo but its material has no `photo=`. Do what it says, unless the user wants another colour or finish than the photo shows.
- Bare metal looks light in a photo where it mirrors a lamp or the sky. That is not its colour: never lighten metal to match, light metal reads as grey paint. Judge it at a spot that mirrors nothing bright.
- Close-ups pick the side where the part is most visible. `"NAME@180"` forces a direction (0 front, 90 right, 180 back), `"NAME@180@50"` also the height in degrees.
- **One final picture per tool call.** `final=True` takes 30-150 s and a call ends after 300 s. Never put `final=True` together with `close=`, and never two final pictures in one call.
- `BUILD LIMIT` on `main.py`: 14 builds before the critic, 8 more once `main_out/before_critic.png` is there. It means: choose the best build in `rounds_image`, `mk.keep` it, build it with `final=True`, then call the critic, or finish if the critic has already given its second verdict.
- **Quick builds are drafts**: hair is thinned to one strand in five and rendering is fast, so shape, colour and position can be judged, but not the fineness of the fur. Thin glass is only shown as see-through, without its real reflections: judge glass on the final picture. Only `final=True` shows and saves the full quality. The last build of `main.py` must therefore be one with `final=True`.
- Every build runs in a Blender of its own that closes by itself; afterwards the finished model is open here to be measured. Never start or stop a Blender yourself and do not render with your own `bpy` code: use `mk.shot`.
- Look at every returned image with the `read` tool. A build whose images you did not open does not count.
- An error that says "Nothing is lost" means your Blender was closed while idle. Send the same call again.

## Workflow

Small, simple request (one mug, a crate, a quick test)? Use "Quick mode" at the end of this section.

### 1. References (do not skip)

- Decide on ONE exact real version (maker, year, variant). Look up its real dimensions on the web.
- Run `mk.refs` with 2-3 short searches. Open the sheet, then open the best photos. If the user gave photos, use those.
  Look at the museum photos first (`real_size`, `more_views`): clean studio light, true dimensions, often several sides of the same object. That is worth more than a prettier photo without sizes.
- **The main photo decides the quality of the whole model.** Take your time for it. The kit cuts the object out of any sharp photo by itself, then knows the exact outline and lays the real colours on your parts.
- Pick the **main reference**: a straight-on side view from far away (little perspective), the whole object visible with nothing in front of it, even light without hard shadows or blown-out spots,
  and **at least 1400 px wide**. A small photo gives bumpy shapes and hides the details. Search again or pass a better image URL.
  A plain background is a bonus, not a must. Prefer a photo with the finish you want (used or new), because colours are measured from it. Animals: see "Animals" in recipes.md first.
- **Machines and products: the camera must have been level and square to the object.** Test: you see neither its top nor its side, upright edges are upright, circles are round.
  A photo taken a little from above looks fine to you and still gives a model that is 10-20 % too tall. Look up the real height too and pass it: `reference(..., size=<width>, height=<height>)`. The kit then checks the photo.
  `photo_problem` or `problem` in a result = throw this photo away and take another one, before you build anything. Do not straighten, stretch or repaint a bad photo.
- **Never take the first usable photo. After every search run `mk.pick("C:/.../project")`**: it judges all photos found so far, throws out the cut-off, hidden and blurred ones and shows the best twelve side by side with a green line round the object.
  Open its picture and write one line per photo into `plan.md`: whole object? every foot, wheel, handle visible? right pose or state? seen from where? Then choose. Nothing fits all of it? Search again with other words, up to three times, and run `mk.pick` again.
  It must also show the finished thing: complete, closed, nothing taken off.
- Things that stick out towards the camera look 5-20 % too big in a photo. Use their real diameter from the maker's data.
- Pick 2-4 **detail photos** that show the other side, the top, and close-ups. Open them again whenever you build that detail.
- For every different surface of the thing get one close, sharp, evenly lit photo as well: the kit takes the real structure from it. It need not be the same specimen, only the same material in the same state.
- Is the thing imaginary or a character? Still collect photos of the real animal, clothing or materials.
- `reference()` finds the object by itself. Open the first `grid`: the green line must run around the object and nothing else.
  A leash, hand or stand is inside it? `without=[(x0, y0, x1, y1)]` in photo pixels (`pixels` in the grid result converts); a slanted shadow: a polygon `without=[[(x, y), (x, y), (x, y)]]`. Several objects in the photo? `box=` around yours. Nothing else needs a box.
  It does not matter which side of the object the photo shows. Build what you see as the front.

**Photos taken at an angle count too, and they need no measuring.** One line in `common.py`:

```python
angle("refs/<photo>.jpg", seen=(<az>, <el>))     # where the photographer stood, guessed by eye
```

`az`: 0 = straight in front. You see one of its sides on the RIGHT half of the picture: positive (20 a little, 45 both sides equally). On the LEFT half: negative. `el`: 0 = level, 15-20 = you just see its top, 35-45 = you look down on it. 20 degrees off do not matter, the wrong side does.
Every build of `main.py` then finds the exact camera from the outline of your model and shows photo and model from the very same place (`angle_image`), with `angle_errors` in mm and `angle_proportions` when another width or depth would fit better.

Use it:

- **always when there is no level photo** (then leave `reference()` out). **Never** give a photo that shows two sides to `reference()`: widths, heights and the photo colours all come out wrong. **A photo from the front that only looks a little down on it (up to about 20 degrees) is a good main photo**: `reference("refs/<photo>.jpg", size=<width>, down=(<degrees>, <y of the front bottom edge>))`. The degrees of a round thing: a level rim forms an oval in the photo, `down = asin(oval height / oval width)`. Everything that measures on the main photo then works, and `photo=0.9` lays its real worn surface onto the model,
- **as a second photo beside `reference()`**, because one side view says nothing about depths. This is where wrong proportions hide,
- **for deep things (furniture, vehicles, buildings), even with a photo from the front**: from close by, near legs look larger and lower than far ones. Give the SAME photo to `angle()` too, and go by `angle_image`.

A second object, a table or a hand is in the picture? `without=[[(x, y), (x, y), ...]]`, a polygon in photo pixels (`mk.grid(photo, pixels=True)`) around it. `angle_image` must show the object alone inside its outline. Never cut an object out by hand.
Colours and structure of an angled photo come through `mk.swatch(photo, box=..., width=...)` and `swatch=`; `photo=` works only with `reference()`.
You need unknown lengths in mm? "Measuring on an angled photo" in recipes.md.

### 2. Project files

```text
project/
  refs/            photos
  common.py        reference, sizes, joints, materials, view, studio. Every script sees its variables
  parts/NAME.py    one file per part. Object names start with the part name: "NAME_Body"
  main.py          one line: part("biggest", "second", "third", ...)
  plan.md          the part table and your progress
```

`common.py`:

```python
spec(size=(<width>, <depth>, <height>))                   # None = unknown. ground=False if it does not stand on the floor. loose=["Cable*"] = trails away (cable, shoulder strap, cord): not measured, may leave the picture
reference("refs/<photo>.jpg", view="front", size=<width>, height=<height>)   # level photo: which side it shows, real width and real height of the object in it
angle("refs/<other photo>.jpg", seen=(<az>, <el>))        # photo taken at an angle, see step 1. No level photo at all? Then this line alone, without reference()
view(az=-20, el=12, aspect=1.33)                          # hero camera
studio(floor="<#hex>", contrast=0.5)                      # light and background, see "Light"
AXIS_Z = <height>                                         # shared heights and joints, read off the grid
mat("<SURFACE_1>", metal=<0|1>, rough=<0..1>, swatch=(<left>, <bottom>, <right>, <top>), photo=0.9)   # one line for every different surface of the real thing,
mat("<SURFACE_2>", "<#hex>", metal=<0|1>, rough=<0..1>, wear=<0..1>, dirt=<0..1>)                      # values from mk.swatch, see "Materials"
```

Lay long objects along X so that the main photo is the `front` view. Then photo coordinates are simply (x, z).

### 3. Split it into parts

Write `common.py` first, then run `mk.grid(project)` and open the image. The green line is the outline that `follow` and `cutout` use. Write `plan.md`: 5-10 parts, one row each:
name | crop (left, bottom, right, top) | thickness in the third direction and where that number comes from | what it touches | the visible details (count the screws, ribs, slots, steps) | status.

A part is something you can perfect in 4 rounds: a wheel, a handle, a face, a seat. Split large, busy bodies further.
Also list the height of every long horizontal line of the whole object (seams, plates, trims, edges), read off one grid: "foot 0 to Z1, body to Z2, rim to Z3, lid to Z4".
A plate that is twice too thick or a seam in the wrong place spoils a model more than a missing screw. All parts use these numbers from `common.py`.
Order them by how much of the picture they fill. The biggest and most recognisable part comes first.

`plan.md` is your memory. After every part write: kept round, what is still wrong. If you lose track, read `plan.md` and carry on from there.

### 4. Surfaces: measure each one once

List every different surface of the real thing in `plan.md` (what a finger would feel as different: another material, another finish, another state of wear).
For each: choose the plainest, largest piece of it in the main photo or a close photo, run `mk.swatch`, open the image and find the test ball that reflects light like the real thing. Write its line into `common.py`.
Guessing here is what makes models look like plastic.

### 5. Rough layout: at most 3 builds

Write a simple version of every part (one or two shapes each, traced from the grid) and `main.py`. Build it.
Open `compare_image` and `angle_image`. Fix until `outline_match_percent` is above 88 (`angle_match_percent` above 85; animals with fur: above 80 for both) and the joints line up.
**Overall proportions are settled here or never**: do what `angle_proportions` and the largest `angle_errors` say before any detail is made.
Set the shared material colours now with `colour_fixes`, so that no part needs a round for colour.

### 6. Perfect the parts, one after another: 4 rounds each

**Before the first round**, open `mk.grid(project, crop=...)` for the part, plus at most 2 closer crops of busy areas. Write down:

- **Edges**: never type an outline that the photo shows. Round: `photo_lathe`. Long: `photo_tube`. Every other edge on the green line: `follow(start, end)` with two roughly read points gives the exact curve.
  It only knows this outer line. A joint inside the object is typed. If `notes` says that a point was moved, it was not on the line.
  Small flat parts (brackets, levers, hooks, tabs): `cutout(box)`. Type points only for joints inside the object: straight stretch = its two end points, a curve gets 4-6.
  To run a part under its neighbour, add a point: `[(X, Z)] + follow(...)`.
- **Cross-section**: flat-sided, rounded or oval? Does the thickness change along the part?
- **Details**: every step, groove, rib, screw, slot, hole, seam, spring, ring, with count and coordinates.
- **Joints between materials**: where exactly does one end and the next begin? Read these lines off a grid crop to the millimetre. They are what a viewer sees first.
- **How the real part was made.** This decides the tool, and it is what makes a model look real instead of computer-made:

| Made by | Looks like | Build it with |
| --- | --- | --- |
| pressed or stamped sheet metal | even thickness, ribs and fields that are part of the skin, ends cut off sharply | `trace(..., press=[rib(...), panel(...)], ends="cut")`. Never lay strips or tubes on top |
| milled from a block | flat faces, small crisp edges, real pockets | `plate` with the traced outline + `cut`, bevel 0.3-0.8 mm |
| turned on a lathe, thrown, spun, blown | round, many small steps in diameter | `photo_lathe`: takes the whole profile off the photo. Typed numbers only for round parts whose edge the photo does not show: one `lathe` with every step in the profile |
| carved, shaped by hand, moulded to fit a hand | flowing, thickness changes all the time, soft edges | `trace` with a `depth` list, `power` 2.5-3.5. With an opening through it: `plate(..., holes=[...], bevel=<measured rounding>)`, often close to half the thickness. Never flat sides with thin bevels: that looks sawn from a board |
| cast | soft corners, blends where shapes meet | several shapes joined with `fuse`, then bolts and holes |
| bent wire, rod, tube, strap, spout, handle, branch, horn | long, seen from its side | `photo_tube`: takes path and thickness off the photo. What the photo does not show: `tube(..., bend=...)`, `flat=` for straps |
| moulded plastic | parting line, even gaps, tiny radii | shells with a 0.3-1 mm gap between them |
| grown: animals, people | muscles flow into each other, real hair | `head`, `body` with `limb` and `blob`, then `fit`, and `fur` last. Read "Animals" in recipes.md |
| cut and sewn: leather, cloth, padding | one soft skin that follows what is inside it, pieces with real edges on top, rows of thread | `body` built roughly, `fit` pulls it onto the photo, `hollow` for the opening, `patch` for every piece, `stitch` for every seam. Read "Cut and sewn" in recipes.md. Never cross-sections typed by eye |
| thin bent sheet or bar | same width all along | `tube(..., flat=...)` or `plate` with a closed outline. Not `trace` |
| grown: plants, food | no straight line, nothing perfectly even | `skin`, `loft`, `leaf`, `rough_up`, colour `fade` |
| ground glass, gripped rings | you look into it; fine even ridges | `optic`, `knurl` |

**The rounds.** Write the whole part before round 1, not just the main shape:

| Round | Goal |
| --- | --- |
| 1 | Main shape from the measured edges, right thickness, and all listed details in place |
| 2 | Outline lies on the photo (`outside_photo_percent` below 2). Real steps, recesses and raised panels with visible depth |
| 3 | Details: right count, size and place. Material colours. Far side, top, bottom and ends finished too |
| 4 | The worst remaining fault in the close-up |

Each round: build with `close=[...]` and `context=[...]`, open `compare_image` first, then `closeup_image` (it ends with the far side). Write the 3 worst differences from the photo
with place and size ("at x=...: the step in the top edge is 4 mm too low"), then fix all three properly before the next build.

- **Worse than before?** `mk.keep(script, N)` first, then try another way. It brings back the part file, not `common.py`: note material changes in `plan.md`. The failed try stays counted. Changes in `common.py` alone do not use up a round of a part. Never repair on top of a change that made it worse.
- **Same fix failed twice?** Use a different construction (another shape function).
- **Do not model scratches, stains, dents or scuffs as objects.** They look like stickers. `wear` and `dirt` do this in the material.
- **After round 4** open `rounds_image`, choose the round that looks most like the photo, `mk.keep` it, update `plan.md`, next part.
  The kit refuses a 5th round. Do not work around this: a new part is worth more than a fifth round.
- Finished after 2 or 3 rounds? Go on to the next part.

### 7. Assemble and get one honest verdict

1. Build `main.py` with `close=[...]` on the joints. Fix gaps, wrong overlaps and parts that do not line up. A part that only fails to fit its neighbours may get 1-2 extra rounds for that: `rounds=6`.
   Measure the finished model against the real data: overall width, height, depth, and the 4 biggest parts (`bounds`). More than 4 % off = fix it now, before any detail.
   `outline_match_percent` should be above 94 (with fur above 86: single hairs always stand out). At most 4 builds.
2. Tune the presentation: camera side, light, backdrop. The object fills the frame and stands out from the background.
   Things that shine need `contrast` near 0.5 (large lamps with dark gaps, so that there is something to mirror); coats, faces and cloth look best at 0-0.2. Take floor and wall colours from the photo, or choose them so that the thing stands out.
   Long things that cannot stand by themselves: `spec(..., ground=False)` and `studio(lying=True, floor="TABLE")` with a table surface made by `mat(..., swatch=...)` from a photo. The kit puts the table behind the model. Never turn the finished model on its side (it loses the photo colours) and never build stands, blocks or cradles: they hide it.
3. Build once with `final=True` and make final pictures of the sides the hero view does not show: `mk.shot(main, az=..., final=True)` for the far side and one three-quarter view, and from below (`el=-35`) if something real is to be seen there.
   Copy the final image to `main_out/before_critic.png` (that also opens the 8 builds after the critic). The critic gets these final pictures, not the quick previews: previews simplify glass, eyes, hair and shine.
   Start ONE critic with the `subagent` tool (`general` agent). It only looks at pictures. Prompt:

```text
You are a CRITIC. Read {{SKILL_DIR}}/references/critic.md and follow it.
Do not use any Blender tool. Judge only from the images.
Real object: <exact version>            What the user asked for: <their words>
Real sizes from the maker's data: <overall width x height x depth, sizes of the 4 biggest parts>     Sizes of the model: <the same, measured>
Photos: <full paths, and which side the main photo shows>
Renders: <full paths: compare image, angle image, final image, final far side, final three-quarter view, close-ups>
Details that must exist: <the list from plan.md>
```

   After starting it, end your reply. You are woken when it answers. No `subagent` tool? Judge it yourself as in `references/critic.md`.
4. Fix the critic's list, worst first. A part that needs work gets 2 more rounds: `mk.build(".../parts/NAME.py", rounds=6)`.
   After the critic: at most 8 builds of `main.py`. More than that made models worse, not better.
   **Never switch `photo=` off or below 0.7 because of a remark about colour, stains or "blotches".** The photo colours are what makes the model look real; without them it looks like plastic.
   Shiny metal is safe: there the photo gives only stains, scratches and wear, never its colour. A wrong tint of metal comes from `color=`, a wrong brightness from `rough=` or the studio.
   Repair the cause: part not exactly on the photo (`follow`, `fit`), a leash or shadow in the photo (`without=`), another main photo. Do not paint over or recolour the photo file either.
   Change one thing at a time, and leave everything on the critic's KEEP list alone.
   `too_bright` in a final build or shot names parts that are burnt out to pure white: repair them before the critic sees them.
5. Rebuild `main.py` and send the new images to the SAME critic (`subagent` with its `sessionID`) for a second verdict.
   Then stop, whatever the verdict is. There is no third verdict: a critic that is asked again and again says PASS in the end, and that PASS is worth nothing. If the first version of something looked better, `mk.keep` it.

### 8. Finish

Build with `final=True`. Open the new final image, `before_critic.png` and the main photo one after another. Is the older one more like the photo? `mk.keep(main, N)` that build. This happens often, above all with animals: after the critic, change only colours, eyes and hair length of an animal, not its shape.
Then compare the final image with the main photo and name the biggest remaining difference. If it is easy to fix, fix it.
If a material uses `photo=`, name the photo, its author and licence (from `mk.refs`) in the report: CC BY photos need a credit when the model is published.
Report the image and `.blend` paths, the critic's last scores, and the weaknesses that are left. Be honest; never write "photorealistic" yourself.

### Quick mode

One script, no parts folder. Plan the real size and 15 or more parts, block out, add detail, then 3-4 rounds of:
open the image, write down the 5 worst faults, fix, rebuild. Then `final=True`.

### Improving an existing model

Ask what is wrong, or list the 5 worst faults yourself. Work only on the parts that have them, with `rounds=` two higher than what they have used.

## Fault list: what to look for

- **Recognition**: would a stranger name this object from the CLAY tile alone? If not, the shape is wrong. Colour will not save it.
- **Proportion**: legs, handles, wheels and heads are the usual errors. Too thick, too thin, too small.
- **Primitive look**: does any main part still look like a plain box, cylinder or ball? Real things taper, curve, flare, have insets and lips. Replace it with `skin`, `loft`, `lathe` or `cut`.
- **Presentation**: is the subject large in the frame, clearly separate from the background, and seen from its best side? Fix `view` and `studio`.
- **Contact**: gaps, parts sunk too deep, parts resting on nothing, handles that do not reach the body.
- **Empty areas**: a big flat surface with nothing on it needs a panel, seam, trim, vent or label that a real one has.
- **Back and sides**: finished too, not only the front.
- **Thickness**: cups, lampshades, boxes and drawers need real wall thickness.
- **Orientation**: do knobs, screens, labels and faces point the right way (front is -Y)?
- **Faces**: view the FRONT tile. Brows that slope down to the nose look angry; eyes too small or too far apart look wrong. The expression must fit the brief.
- **Stuck-on look**: tufts, fringes and patches that read as separate lumps. Overlap them more, make them thinner, or `fuse` them in.
- **Computer-made look**: puffy ends on sheet metal, ribs or strips lying on top of a surface, every edge equally round, every part the same colour, mirror-bright metal where the photo has dull metal.
- **Overdone**: strong grain, heavy scratches, blotches, more wear than in the photo. Turn it down.
- **Wobbly edges**: a line that is straight on the real thing must be straight. Remove points from the trace.
- **Clutter**: props the user did not ask for. Remove them unless they clearly help.
- **Passing through**: cables, straps, wires, handles and levers run over a surface or beside it, never through it. No `CLIPPING` line may be left when you call the critic.
- **Colour**: too saturated, all the same tone, or a material that looks like the wrong stuff.

## Kit reference

Units are metres, Z is up, the FRONT faces -Y, right is +X, the model stands on z=0, centred on x=0.
Rotations are in degrees. Colours are "#RRGGBB" strings. All functions are already imported in your script.
`at` is the part's centre unless noted. With `anchor="bottom"`, `at` is the middle of its underside, so you can stack without halving heights.
Bevels, smooth shading, lighting and cameras are automatic. Change them only when the picture needs it.
Long objects may lie along X, with the side that the main photo shows facing the front (-Y); then mirror their two sides with `mirror(name, "Y")`.

**Setup (common.py, or the top of a single script)**

```python
spec(size=(W, D, H), parts={"NAME": (w, d, h), "OTHER": None})  # what you planned; check() compares
view(az=35, el=18, lens=70, aspect=1.33)   # az 0=front, 90=right side, -35=front-left. aspect 0.8 = portrait (characters), 1.78 = long objects
studio(floor="#hex", wall="#hex", contrast=0.5, warm=0)   # see "Light"
```

**Shapes**: every one is `f("Name", ..., "MaterialName")`

| Call | Use it for |
| --- | --- |
| `photo_lathe(name, bottom, top, mat, x=None, wall=0, closed=None, deep=1, axis="Z", side=None, skip=[])` | **first choice for everything round** that shows its edge in the main photo: measures the profile itself, every bead and curve, to a fraction of a mm. `bottom`, `top` = heights off the grid; one call per part or material. Spouts and handles beside it are left out by themselves. `wall=` hollow (`closed="top"` for a lid). `axis="X"` = lies across the picture. `deep=0.9` = oval |
| `photo_tube(name, start, end, mat, via=[...], thick=None, mouth=None, wall=0, inside=None)` | **first choice for everything long** the main photo shows from its side: spout, handle, pipe, leg, branch, horn. `start`, `end` = (x, z) in the middle of its thickness. A loop needs `via=[(x, z)]`, its outermost point. `thick=` = size towards the camera when it is not round. Open end (spout, pipe): `mouth=((x, z), (x, z))`, both ends of the opening, instead of `end` |
| `band(name, on, z, height, mat, lift=None)` | painted line, trim or hoop all round a `photo_lathe` part, follows its shape. `radius_at(on, z)` = its radius at that height |
| `trace(name, edge_a, edge_b, depth, mat, view="front", power=4, at=0, press=[], ends="round")` | **first choice for all other parts the photo shows**: a solid between two edges read off the grid, e.g. the top and bottom line of a handle. Points are (x,z) for view front, (y,z) right, (x,y) top. `depth` = thickness, or `[(0, 0.030), (1, 0.040)]` along the length. `power` 2 = oval section, 4 = soft box, 9 = flat sides. `smooth=False` keeps every corner (sheet metal). `ends="cut"` = sharp sawn-off ends instead of rounded ones |
| `follow(start, end, via=None)` | **the real edge from the photo** between two points near the green line, ready for `trace`. Takes the shorter way round, or the way past `via`. `trace("NAME_Body", follow(TOP_START, TOP_END), follow(BOTTOM_START, BOTTOM_END), THICKNESS, "SURFACE_1", power=3)`, each point (x, z) |
| `cutout((left, bottom, right, top), holes=False)` | the real silhouette inside a box of the photo, for `plate`: `o, h = cutout((LEFT, BOTTOM, RIGHT, TOP), holes=True); plate("NAME_Body", o, THICKNESS, (0, Y, 0), "SURFACE_2", plane="XZ", holes=h)` |
| `photo_holes(left, bottom, right, top, n=1, light=False)` | **every opening the main photo shows, measured**: vents, slots, sound holes, windows, keyholes, cut-outs. Box in metres off the grid, a little larger than the opening; `n` = how many are in it. `plate("NAME_Front", OUTLINE, DEPTH, AT, "SURFACE", plane="XZ", holes=photo_holes(LEFT, BOTTOM, RIGHT, TOP))`. Typed openings lie beside their picture in the photo colours and are seen twice |
| `press=[rib(k, t0, t1, width, height), panel(k0, k1, t0, t1, height)]` | inside `trace`: ribs and fields **stamped into the surface**. `k` = 0 at edge_a, 1 at edge_b; `t` = 0..1 along. Ribs follow the curve of the part by themselves. Negative height = groove or sunk field. `side="near"` = only the side in the photo |
| `skin(name, rings, mat)` | **the most powerful tool**: a surface through your own cross-sections. `rings` = list of rings, each a list of the same number of (x,y,z) points. Compute them in a loop. Few points are rounded into a smooth surface, corners sharper than about 50 degrees stay. For hulls, blades, fins, fenders, handles, shells. Shows it in the photo? Then `trace` with `follow` or `body` with `fit` is more exact |
| `mesh(name, verts, faces, mat)` | any other geometry of your own |
| `box(name, (x,y,z), at, mat, bevel=None, rot=(0,0,0), taper=1, anchor="center")` | panels, boards, housings. `taper=0.8` narrows the top |
| `cyl(name, r, h, at, mat, axis="Z", r2=None, hole=0, bevel=None)` | rods, discs, cones; `hole` makes rings, pipes, tyres. `axis="-Y"` points to the front |
| `ball(name, size, at, mat, power=2)` | spheres, eggs; `power=3..5` = soft pebble/box shapes |
| `lathe(name, [(r,z),...], at, mat, axis="Z", wall=0, smooth=False)` | anything turned or round about one axis. Profile runs bottom to top; with `axis="X"` that is towards +X, with `"-Y"` towards the front. `at` is where z=0 sits. It is solid unless you give `hole=` or `wall=`. Many small steps: `round=0.0005`. `wall=0.003` = open hollow vessel. `hole=0.02` = ring with a hole through it (bezels, collars). `smooth=True` = flowing curves |
| `tube(name, [(x,y,z),...], r, mat, bend=None)` | handles, cables, frames, limbs, tails, branches. `r` may be one radius per point to taper, or one `(side, up)` pair per point for oval, changing sections: fur tufts, limbs, horns, scarves. `bend=0.03` = straight pipe with rounded corners (not longer than half of the shortest stretch). `flat=(1,0.2)` = strap |
| `ring(name, radius, r, at, mat, axis="Z")` | hoops, rims, trims, tyres, O-rings. Always use this for circles, not `tube` |
| `loft(name, [(pos,width,height,centre_up),...], mat, axis="Y", power=2.6)` | long smooth bodies whose section changes along the way. `power` 2=oval, 4=boxy |
| `plate(name, outline, depth, at, mat, plane="XY", holes=[])` | any flat cut-out: brackets, side panels, gears, signs. `plane="XZ"` faces front, `"YZ"` faces side. Holes may not overlap or reach over the edge. **Swollen or hollowed faces** (instrument tops, shields, lids, badges, hoods, spoons, seats): `arch=0.015` = the front swells by that much, `(0.015, 0.01)` = the back too, `(0.015, -0.015)` = a bent sheet of even thickness; `rim=0.003` = flat border, `run=0.04` = how far from the edge it climbs. Works with `holes=`. Never bend a plate by hand |
| `cushion(name, (x,y,z), at, mat, puff=0.5)` | seat pads, pillows, mattresses, with piping |
| `text(name, "ABC", size, depth, at, mat, face="front", arc=None, start=90, font="sans")` | lettering. `face` = front, back, left, right, top, bottom. `on="NAME"` lays the letters onto a curved or sloping part. `arc=0.018` = round a circle with its centre at `at` (dials, rings); negative = readable at the bottom, with `start=-90`. Printed or engraved: `depth=0.0001` and a dull material (`rough=0.9`). Fonts: sans bold serif script mono din |
| `knurl(name, r, h, at, mat, axis, teeth=None, kind="straight", hole=0)` | grip rings with real ridges: straight, diamond, scallop. The default is fine. In front of an `optic` it needs `hole=` |
| `window(name, w, h, at, "FRAME_MAT", face="front", tint="<#hex behind the glass>")` | **small framed glass windows**: gauge, display, lamp, peephole. `at` = its centre ON the surface; no hole needed. Always use it instead of flat glass or black plates: those turn into white cards |
| `optic(name, r, at, axis="-Y", coating="<#hex of the coloured reflections>", iris=0.55)` | a real lens to look into: coated glass, black stepped barrel, aperture blades. For everything round that you look INTO through glass. Quick previews show it black; the final render shows glass. Do not rebuild its glass material and do not add aperture blades of your own: they turn into a star. Change `coating`, `iris` and `bulge` only, and judge it in a final picture. `r` = the glass you see in the photo, measured on a grid crop; every ring in front of it needs `hole=` |
| `body(name, [shapes], mat, blend)` | **animals, people, hands**: one skin over `limb((x,y,z,r), (x,y,z,r), ...)`, `blob(center, size, rot)` and `carve(...)`, which flow into each other. `pair=True` mirrors a shape across x=0 (body faces the front), `pair="Y"` across y=0 (body lies along X and is seen from its side) |
| `eye(name, r, at, look, iris="<#hex>", pupil="round", lid="LID_MAT", open=0.6, pair=True)` | wet eyeball with iris, pupil and eyelids. pupil: round, oval, slit (upright), bar (lying): look at the photo. Returns a list: ball and two lids |
| `ear(name, base, tip, width, mat, cup=0.45, point=1.7, pair=True, inner="EarSkin")` | thin cupped ear |
| `head(name, eyes=((x,z),(x,z)), nose=(x,z), ears=((x,z),(x,z)), y, coat, snout=, width=, crown=, chin=, muzzle_width=, nose_width=, eye_size=, ear_width=, gaze=, pupil=)` | **the head of any furry animal, built from your measurements**: skull, cheeks, muzzle, jaw, eyes with lids, nose, ears, whiskers, hair; placed, turned and tilted as in the photo. It knows no kinds of animals. Always use it: heads built by hand came out clearly worse. How to measure: "Animals" in recipes.md. Side view with one visible eye: `eyes=((x,z),), turn=, eye_gap=` |
| `paw(at, length, width, to=(0,-1,0), toes=4)` | shapes of a foot or paw with toes, to add to a `body`: `body("Leg_L", [limb(...)] + paw(HEEL, LENGTH, WIDTH), "LegCoat", detail=WIDTH/34)` |
| `claws("Leg_*", 0.007, "Claw")` | claws or nails on every toe made by `paw`, sitting on the toes by themselves. One line after `fit`, before `fur`. The number is the visible length in m, measured on the photo. `bend=` 0.2 blunt digger .. 0.8 hooked hunter. Never place claws by hand |
| `fit("*", fur={...})` | **pulls soft bodies onto the photo**: outline and depth. After all soft parts, before `fur`, `hollow`, `patch`. For animals, leather, cloth, plush, statues, food; not for machines. `fixed=["Name"]` keeps a part where it is |
| `hollow(name, WALL, "LINING", side="top")` | opens a soft body on one side and gives it an even wall with a rounded edge and a lining: shoe, bag, sleeve, hat, basket |
| `patch(name, outline, on, thick, mat, side="front")` | **a layer that follows a curved surface**: leather piece, pocket, collar, label, plate, bandage. `outline` = closed list of (x, z). `side="both"` = near and far side |
| `stitch(name, points, on, mat, length=0.003, gap=0.0012, r=0.0004, rows=1)` | **a seam of real thread** along (x, z) points on a surface. `side="both"` too |
| `fur(parts, length, mat, comb, lie, clump, bare, avoid)` | **real hair**, always last. `length` and `comb` may be lists of control points |
| `leaf(name, length, width, at, mat, bend=40, rot)` | leaves, petals, feathers, ears. Grows along +X; `rot=(0,-60,angle)` tilts it up and turns it |
| `bolt(name, r, at, axis="-Y", mat, kind="hex")` | hex, allen, slot, rivet heads |

Outline helpers for `plate`: `rrect(w,h,r)`, `ellipse(w,h)`, `gear(teeth,r,depth)`, `fillet(points, r, closed=True)`, `curve(points, n, closed=True)`.

**Combine and repeat**

| Call | Effect |
| --- | --- |
| `with group("Frame"):` | puts the parts in a named collection |
| `mirror("Leg_FL")` | mirrored copy across x=0, renamed `_FR`. Build ONE side only, then mirror |
| `mirror("Leg_FL", "Y")` | copy across y=0, renamed `_BL` |
| `copies(obj, [(dx,dy,dz),...])` | copies moved by offsets (not positions) |
| `radial(obj, count, center, axis)` | spokes, petals, bolts, chair bases |
| `scatter(obj, on, count, scale=(.7,1.2), up=.5)` | grass, leaves, stones, sprinkles on a surface |
| `cut(target, cutter)` | boolean hole or recess; the cutter is any shape and is deleted. It must poke out of the surface |
| `fuse(name, [parts], mat)` | melts overlapping parts into one smooth skin. Use for animals, characters, hands |
| `snap(obj, to, side="top")` | moves obj until it touches `to` (top/bottom/left/right/front/back) |
| `stick(obj, to, side="front", out=0.5)` | puts eyes, badges, buttons onto a curved surface. `out` 0.5 = half sunk, 1 = sitting on it |
| `drape(points, to, side="front", lift=0, n=None)` | projects path points onto a surface: `tube("Smile", drape([...], "Head"), 0.003, "Dark")`. For smiles, brows, trims, laces, cables. `n=24` hugs a bumpy surface, `lift` = radius of the tube lays it on top |
| `move(objs, by, rot, about)` | moves or rotates finished parts together |
| `rough_up(obj, amount, size)` | uneven surface for rock, bark, bread |
| `bounds(obj, hair=False)` | real min, max, size, center; `hair=True` counts the fur. Use it instead of guessing |

Wherever a function takes an object you can give its name, a list, or a pattern with `*`: `mirror("*_L")`, `mirror("Rib_L*")`.
`loft` ends are closed for you: a narrow end becomes a point, a wide end a rounded rim that adds up to 18% of its smaller width.
`fuse` deletes its input parts, so `spec(parts=...)` must use the name of the fused result.

**Materials.** There are no ready-made ones. You say what you see on the real thing: `mat("NAME", "#hex", metal=0, rough=0.5, ...)`

| Look at the real thing | Say |
| --- | --- |
| Is it bare metal, mirroring in its own colour? Painted, lacquered or coated metal is not | `metal=1`. Its colour is what its LIT parts show, not the average: leave the hex out and give `swatch=`, or type `color_if_bare_metal` from `mk.swatch` |
| How sharp are lamps and windows in it? Perfect mirror 0.03, outline still clear 0.2, a soft blob 0.35, only a sheen 0.5-0.6, nothing 0.8-1 | `rough=` |
| A clear gloss lies on top of the colour: varnish, glaze, polish | `lacquer=0..1` |
| You can look through it | `clear=1, ior=1.5` (look the number up). Colour = what you see through the whole empty vessel. The space behind a pane must really be hollow. Leave its shader alone: the final render lets the light through by itself |
| Light enters and glows where it is thin | `soft=0.1..0.6` |
| A pale rim of tiny fibres against the light | `fuzz=0.2..0.6` |
| It shines by itself | `glow=` strength |
| It is covered with hair | `hair=True`, and `fur()` later |
| Edges are rubbed, the surface scratched | `wear=0.2` lightly used, `0.5` old; `under="#hex"` = what shows below, `under_metal=1` if that is bare metal |
| Dark crevices | `dirt=0.2..0.4` |

`mk.swatch` answers colour, metal and rough by comparison. Real colours are muted: hardly anything is pure black, white or a full red.

**The structure** (grain, weave, pebbles, rust, stains, brushing) decides whether it looks real. Three sources, the best first; the first two work together:

1. `photo=0.9` lays the main photo itself onto the part, spot by spot. For every part that lies exactly on the photo (`follow`) and has no modelled details of its own. The biggest step from "computer model" to "real thing".
2. `swatch=(left, bottom, right, top)` takes the structure of a plain piece of the main photo, without its light and shadow, and continues it over all sides of the part. A piece of any other photo: `swatch=("refs/<photo>.jpg", (x0, y0, x1, y1), <width of the piece in m>)`.
   Use it for every surface, also below `photo`: then the sides that the photo does not show match. Take a piece without edges, letters, screws or strong reflections, at least 200 pixels wide. `along="long"` = grain and lines run along the longest side of each part, also of slanting ones; without it they lie as in the photo. Cut ends show the ends of the fibres by themselves. Fibres in the piece must run level or upright, not aslant.
3. `layers=[layer(...), ...]` when no photo shows it closely enough. You describe what you see, in metres: `layer("streak", (LENGTH, WIDTH), "#hex", relief=-DEPTH)` fibres, grain, brushing; `"cell"` pebbles, scales, cracks; `"tile"` anything laid in rows; `"dot"` spots and pits; `"cloud"` uneven patches. Two or three layers of different size look real, one looks like a pattern.

- Bare metal takes only stains, scratches and wear from a photo, never its colour or what it mirrors.
- `photo`: parts that the photo does not show (top, back, underside) take over its tone by themselves: give them the SAME material as the front. The far side gets the plain material; `photo_side="both"` mirrors the photo onto it, for parts without fittings or letters. Not for coats: the kit gives the far side of an animal the colours of the near side by itself.
  Small modelled parts are erased from the photo colours under them, so nothing is seen twice: give them a material of their own without `photo`, and put them where the photo has them.
  **You still see a detail of the photo beside your own part? Then your part is in the wrong place. Read the position again off a grid crop and move it there.** Never answer with `photo=0`: the real surface is worth more than any single detail.
  Ribs and slots stay in the photo: model them exactly on those in the photo. Never use `photo` for glass, mirrors or small loose parts.
- Hair and skin: `photo=1`; sides that the photo does not show get matching coat by themselves, in the colour of the material's hex. Blue shade and green grass light are removed by the kit.
- Grain or pebbles from a `swatch` too rough? `bump=0.5` takes away relief and keeps the picture. Never swap a photo structure for `layers` because of one remark: compare both final pictures first.
- With `photo` or `swatch`, `wear` and `dirt` stay at 0.2 or below: the photo already has them. More than the photo shows looks like a costume prop.
- Colours can blend inside one part: `fade=("Z", "#hex", 0.10, 0.05)` turns to that colour between z=0.10 and z=0.05; `("T", "#hex", 0.6, 0.7)` along a tube, loft or skin (0 = start, 1 = end). A list of fades is allowed. Never cover a tip with a second object.
- Two surfaces of the real thing never share one material, even when both are "the same" stuff: made differently, touched differently, they differ by a small step in tone and roughness.

**Light**: `studio(floor="#hex", wall="#hex", contrast=0.5, warm=0, strength=1, key=(az, el), lying=False, sun=False)`

`contrast` 0 = soft light from all sides, 0.5 = large lamps with dark gaps, 1 = one strong lamp and deep shadows. `warm` -1 bluish .. 1 evening sun. `key` = where the main light comes from, seen from the camera: take it from the shadows in the photo.
Matte surfaces, floor and wall come out in the colour you give, so take their hex from the photo. `floor` may be the name of one of your materials, made above that line. `sun=True` = outdoors. `strength=0` = no lamps, you add your own.

`references/recipes.md` has one complete script to learn the syntax from, and how to build things by the way they are made: assembled, turned, pressed, carved, sewn, grown, with fur, with a face, with glass to look into. Read the sections that fit before writing a script.

## Rules that prevent the common failures

1. Overlap parts by 1-3 mm where they join. Exactly touching faces flicker; gaps look broken.
2. Offset stacked faces: a trim stands proud of its panel by at least 1 mm.
3. Unique names, no `Cube.001`. Re-using a name REPLACES the old part.
4. In loops, put the index in the name: `f"Slat_{i+1}"`.
5. Left and right come from `mirror`, never from typing both sides.
6. If you probe the scene with your own code, assign a dict to `result` (never a list) to get values back. `from modelkit import *` gives you `follow`, `cutout` and the rest there. Objects are new after every build or shot: look them up by name again. If the same fix fails twice, delete that part and build it another way (another shape function).
7. Do not make the model simpler to silence a warning.
8. Do not restart the whole script to fix one part. Edit that part.
9. Scenes: finish the main object first. Then add a base and 2-4 supporting props at lower detail.

## If you must use raw `bpy` (Blender 5.3)

Allowed inside the script for things the kit lacks. These old habits crash or do nothing:

- `BLENDER_EEVEE_NEXT` is gone; the engine is `BLENDER_EEVEE`.
- `mesh.use_auto_smooth` is gone; use `mesh.shade_smooth()` then `mesh.set_sharp_from_angle(angle=...)`.
- Principled inputs are `Specular IOR Level`, `Transmission Weight`, `Coat Weight`, `Sheen Weight`, `Subsurface Weight`, `Emission Color`.
- Avoid `bpy.ops`; make meshes with `bpy.data.meshes.new` + `from_pydata`, and link objects to a collection.
- Boolean solvers are `EXACT`, `FLOAT`, `MANIFOLD` (not `FAST`).
- Check anything else with `tools.blender.get_python_api_docs({ identifier: "bpy.types.X" })`. Do not guess.
