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
The only subagent is the critic in step 6.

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
| `result = mk.refs(["AK-47 rifle", "AKM receiver"], "C:/.../project/refs")` | downloads reference photos and makes a numbered sheet. Search terms of 2-3 words, or direct image URLs |
| `result = mk.grid("C:/.../refs/ref_03.jpg", view="front", size=0.87)` | draws a metric grid over a photo |
| `result = mk.grid("C:/.../project", crop=(-0.12, 0.0, 0.06, 0.18))` | same, zoomed to one part, using `reference()` from common.py. Also returns the measured outline |
| `result = mk.build("C:/.../project/main.py")` | builds everything. Options: `close=["Name"]`, `final=True`, `export="glb"` |
| `result = mk.build("C:/.../project/parts/stock.py", close=["Stock_Body"], context=["receiver"])` | builds one part alone. `context` also loads neighbours to test the fit |
| `result = mk.shot("C:/.../project/main.py", az=180, el=10)` | one extra picture of the last build from any side: az 90 = right, 180 = back, `el=-40` = from below; `close="Name"` fills the frame, `margin=3` = more air around it, `final=True` = final quality |
| `result = mk.keep("C:/.../project/parts/stock.py", 2)` | puts round 2 of a part back. With `main.py` it puts the whole project back |

- `"ok": false` means a script crashed: read `error`, `file`, `line`, `signature`, fix that line, rebuild. Crashes do not use up a round.
- `outline_match_percent` for things with fur stays at 80-92, because hair stands out. Do not chase it there; look at the pictures.
- `outline_errors` says where the shape is off and by how many mm. `gaps` lists places where you look through the model but not through the photo, or the other way round.
  `colour_fixes` says which hex value to change to. `notes` says what the kit changed or could not do. Read and follow all four.
  Ignore `colour_fixes` for anything the user wants in another colour than the photo.
- `material_errors` = a part lies where the photo shows another material: wood on a metal band, leather on a chrome plate. It says how far. **Open `material_image`: red = this part covers something that is another material in the photo.** Shorten the part to the green area and lengthen its neighbour, until the list is empty. Do this before you call the critic. It is measured, not a matter of light: never explain it away as shadow, and never switch `photo` off to silence it.
- Steel in a studio photo looks light because it mirrors the lamps. Never lighten metal to match: light steel reads as grey paint.
  Gun steel stays between `#2E3034` and `#6A6D71`.
- Close-ups pick the side where the part is most visible. `"TailLight@180"` forces a direction (0 front, 90 right, 180 back).
- **One final picture per tool call.** `final=True` takes 30-150 s and a call ends after 300 s. Never put `final=True` together with `close=`, and never two final pictures in one call.
- `BUILD LIMIT` on `main.py` (16 builds) means: choose the best build in `rounds_image`, `mk.keep` it, finish.
- Look at every returned image with the `read` tool. A build whose images you did not open does not count.
- An error that says "Nothing is lost" means your Blender was closed while idle. Send the same call again.

## Workflow

Small, simple request (one mug, a crate, a quick test)? Use "Quick mode" at the end of this section.

### 1. References (do not skip)

- Decide on ONE exact real version (maker, year, variant). Look up its real dimensions on the web.
- Run `mk.refs` with 2-3 short searches. Open the sheet, then open the best photos. If the user gave photos, use those.
- **The main photo decides the quality of the whole model.** Take your time for it. The kit cuts the object out of any sharp photo by itself, then knows the exact outline and lays the real colours on your parts.
- Pick the **main reference**: a straight-on side view from far away (little perspective), the whole object visible with nothing in front of it, even light without hard shadows or blown-out spots,
  and **at least 1400 px wide**. A small photo gives bumpy shapes and hides the details. Search again or pass a better image URL.
  A plain background is a bonus, not a must. Prefer a photo with the finish you want (used or new), because colours are measured from it. Animals: see "Animals" in recipes.md first.
- **Machines and products: the camera must have been level and square to the object.** Test: you see neither its top nor its side, upright edges are upright, circles are round.
  A photo taken a little from above looks fine to you and still gives a model that is 10-20 % too tall. Look up the real height too and pass it: `reference(..., size=0.87, height=0.25)`. The kit then checks the photo.
  `photo_problem` or `problem` in a result = throw this photo away and take another one, before you build anything. Do not straighten, stretch or repaint a bad photo.
  It also reports photos where the object is cut off or where plants, stones or an edge hide its feet. Try 2-3 candidates with `mk.grid(photo, view="front", size=...)` and take the one without a problem.
  It must also show the finished thing: lens mounted, magazine in, doors closed.
- Things that stick out towards the camera (lens, headlight, handle) look 5-20 % too big in a photo. Use their real diameter from the maker's data.
- Pick 2-4 **detail photos** that show the other side, the top, and close-ups. Open them again whenever you build that detail.
- Is the thing imaginary or a character? Still collect photos of the real animal, clothing or materials.
  If no straight-on view exists, skip `reference()` and compare by eye.
- `reference()` finds the object by itself. Open the first `grid`: the green line must run around the object and nothing else.
  A leash, hand or stand is inside it? `without=[(x0, y0, x1, y1)]` in photo pixels (`pixels` in the grid result converts). Several objects in the photo? `box=` around yours. Nothing else needs a box.
  The wrong side of the object in the photo is fine: a rifle photo with the muzzle on the left shows its left side. Build what you see as the front.

### 2. Project files

```text
project/
  refs/            photos
  common.py        reference, sizes, joints, materials, view, studio. Every script sees its variables
  parts/NAME.py    one file per part. Object names start with the part name: "Stock_Body"
  main.py          one line: part("receiver", "stock", "magazine", ...)
  plan.md          the part table and your progress
```

`common.py`:

```python
reference("refs/ref_03.jpg", view="front", size=0.87, height=0.25)   # which side the photo shows, real width and real height of the object in it
spec(size=(0.87, None, None), ground=False)              # ground=False if it does not stand on the floor
view(az=-20, el=12, aspect=1.9)                           # hero camera
studio("photo")                                           # softboxes, best for metal and products. "flatlay" = lying on a table
BORE_Z = 0.205                                            # shared heights and joints, read off the grid
mat("Steel", "blued", "#6A6D71", wear=0.25, dirt=0.35)
mat("Walnut", "wood", "#6E3521", rough=0.42, wear=0.2, dirt=0.3, photo=0.9)   # photo: the real grain and dirt from the photo
```

Lay long objects along X so that the main photo is the `front` view. Then photo coordinates are simply (x, z).

### 3. Split it into parts

Write `common.py` first, then run `mk.grid(project)` and open the image. The green line is the outline that `follow` and `cutout` use. Write `plan.md`: 5-10 parts, one row each:
name | crop (left, bottom, right, top) | thickness in the third direction and where that number comes from | what it touches | the visible details (count the screws, ribs, slots, steps) | status.

A part is something you can perfect in 4 rounds: a stock, a wheel, a face, a seat. Split large, busy bodies further.
Also list the height of every long horizontal line of the whole object (seams, plates, trims, edges), read off one grid: "base plate 0-0.0062, leather to 0.049, top cover to 0.077".
A plate that is twice too thick or a seam in the wrong place spoils a model more than a missing screw. All parts use these numbers from `common.py`.
Order them by how much of the picture they fill. The biggest and most recognisable part comes first.

`plan.md` is your memory. After every part write: kept round, what is still wrong. If you lose track, read `plan.md` and carry on from there.

### 4. Rough layout: at most 3 builds

Write a simple version of every part (one or two shapes each, traced from the grid) and `main.py`. Build it.
Open `compare_image`. Fix until `outline_match_percent` is above 88 and the joints line up.
Set the shared material colours now with `colour_fixes`, so that no part needs a round for colour.

### 5. Perfect the parts, one after another: 4 rounds each

**Before the first round**, open `mk.grid(project, crop=...)` for the part, plus at most 2 closer crops of busy areas. Write down:

- **Edges**: every edge that lies on the green line comes from the photo itself: `follow(start, end)` with two roughly read points gives the exact curve.
  It only knows this outer line. A joint inside the object is typed. If `notes` says that a point was moved, it was not on the line.
  Small flat parts (sights, brackets, triggers, levers): `cutout(box)`. Type points only for joints inside the object: straight stretch = its two end points, a curve gets 4-6.
  To run a part under its neighbour, add a point: `[(0.196, 0.201)] + follow(...)`.
- **Cross-section**: flat-sided, rounded or oval? Does the thickness change along the part?
- **Details**: every step, groove, rib, screw, slot, hole, seam, spring, ring, with count and coordinates.
- **Joints between materials**: where exactly does wood end and metal begin? Read these lines off a grid crop to the millimetre. They are what a viewer sees first.
- **How the real part was made.** This decides the tool, and it is what makes a model look real instead of computer-made:

| Made by | Looks like | Build it with |
| --- | --- | --- |
| pressed or stamped sheet metal (magazine, cover, bonnet, fender, tin) | even thickness, ribs and fields that are part of the skin, ends cut off sharply | `trace(..., press=[rib(...), panel(...)], ends="cut")`. Never lay strips or tubes on top |
| milled from a block (receiver, engine part, camera body) | flat faces, small crisp edges, real pockets | `plate` with the traced outline + `cut`, bevel 0.3-0.8 mm |
| turned on a lathe (barrel, knob, leg, bottle, lens ring) | round, many small steps in diameter | one `lathe` with every step in the profile |
| carved or shaped wood, moulded grips | flowing, thickness changes all the time, soft edges | `trace` with a `depth` list, `power` 2.5-3.5 |
| cast (sight base, bracket, stove, tool head) | soft corners, blends where shapes meet | several shapes joined with `fuse`, then bolts and holes |
| bent wire, rod, tube, strap | same section all along, tight round bends | `tube(..., bend=...)`, `flat=` for straps |
| moulded plastic | parting line, even gaps, tiny radii | shells with a 0.3-1 mm gap between them |
| grown: animals, people | muscles flow into each other, real hair | `head`, `body` with `limb` and `blob`, then `fit`, and `fur` last. Read "Animals" in recipes.md |
| thin bent sheet or bar (trigger guard, bracket, spring clip) | same width all along | `tube(..., flat=...)` or `plate` with a closed outline. Not `trace` |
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
with place and size ("x=0.29: the comb step is 4 mm too low"), then fix all three properly before the next build.

- **Worse than before?** `mk.keep(script, N)` first, then try another way. It brings back the part file, not `common.py`: note material changes in `plan.md`. A build after changes in `common.py` only does not use up a round. Never repair on top of a change that made it worse.
- **Same fix failed twice?** Use a different construction (another shape function).
- **Do not model scratches, stains, dents or scuffs as objects.** They look like stickers. `wear` and `dirt` do this in the material.
- **After round 4** open `rounds_image`, choose the round that looks most like the photo, `mk.keep` it, update `plan.md`, next part.
  The kit refuses a 5th round. Do not work around this: a new part is worth more than a fifth round.
- Finished after 2 or 3 rounds? Go on to the next part.

### 6. Assemble and get one honest verdict

1. Build `main.py` with `close=[...]` on the joints. Fix gaps, wrong overlaps and parts that do not line up.
   Measure the finished model against the real data: overall width, height, depth, and the 4 biggest parts (`bounds`). More than 4 % off = fix it now, before any detail.
   `outline_match_percent` should be above 94. At most 4 builds.
2. Tune the presentation: camera side, light, backdrop. The object fills the frame and stands out from the background.
   Products, tools, weapon props, metal: `studio("photo")`, or `studio("flatlay", backdrop=...)`, which looks most like a real photo for flat, long objects.
   Rifles, swords, guitars: `spec(..., ground=False)` and `studio("flatlay", backdrop="concrete")`. The kit puts the table behind the model. Never turn the finished model on its side (it loses the photo colours) and never build stands, blocks or cradles: they hide it.
   Furniture, animals, characters: `light`, `warm` or `dusk`.
3. Build once with `final=True` and make final pictures of the sides the hero view does not show: `mk.shot(main, az=..., final=True)` for the far side and one three-quarter view.
   Copy the final image to `before_critic.png`. The critic gets these final pictures, not the quick previews: previews show wrong glass, eyes, hair and shine.
   Start ONE critic with the `subagent` tool (`general` agent). It only looks at pictures. Prompt:

```text
You are a CRITIC. Read {{SKILL_DIR}}/references/critic.md and follow it.
Do not use any Blender tool. Judge only from the images.
Real object: <exact version>            What the user asked for: <their words>
Real sizes from the maker's data: <overall width x height x depth, sizes of the 4 biggest parts>     Sizes of the model: <the same, measured>
Photos: <full paths, and which side the main photo shows>
Renders: <full paths: compare image, final image, final far side, final three-quarter view, close-ups>
Details that must exist: <the list from plan.md>
```

   After starting it, end your reply. You are woken when it answers. No `subagent` tool? Judge it yourself as in `references/critic.md`.
4. Fix the critic's list, worst first. A part that needs work gets 2 more rounds: `mk.build(".../parts/stock.py", rounds=6)`.
   After the critic: at most 8 builds of `main.py`. More than that made models worse, not better.
   **Never switch `photo=` off or below 0.7 because of a remark about colour, stains or "blotches".** The photo colours are what makes the model look real; without them it looks like plastic.
   Repair the cause: part not exactly on the photo (`follow`, `fit`), a leash or shadow in the photo (`without=`), another main photo. Do not paint over or recolour the photo file either.
   Change one thing at a time, and leave everything on the critic's KEEP list alone.
5. Rebuild `main.py` and send the new images to the SAME critic (`subagent` with its `sessionID`) for a second verdict.
   Then stop, whatever the verdict is. There is no third verdict: a critic that is asked again and again says PASS in the end, and that PASS is worth nothing. If the first version of something looked better, `mk.keep` it.

### 7. Finish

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
- **Computer-made look**: puffy ends on sheet metal, ribs or strips lying on top of a surface, every edge equally round, every part the same colour, bright chrome where the photo has dull steel.
- **Overdone**: strong grain, heavy scratches, blotches, more wear than in the photo. Turn it down.
- **Wobbly edges**: a line that is straight on the real thing must be straight. Remove points from the trace.
- **Clutter**: props the user did not ask for. Remove them unless they clearly help.
- **Passing through**: cables, straps and scarves must run over a surface, not through it.
- **Colour**: too saturated, all the same tone, or a material that looks like the wrong stuff.

## Kit reference

Units are metres, Z is up, the FRONT faces -Y, right is +X, the model stands on z=0, centred on x=0.
Rotations are in degrees. Colours are "#RRGGBB" strings. All functions are already imported in your script.
`at` is the part's centre unless noted. With `anchor="bottom"`, `at` is the middle of its underside, so you can stack without halving heights.
Bevels, smooth shading, lighting and cameras are automatic. Change them only when the picture needs it.
Long objects (rifles, boats, trains) may lie along X, with the side that the main photo shows facing the front (-Y); then mirror their two sides with `mirror(name, "Y")`.

**Setup (common.py, or the top of a single script)**

```python
spec(size=(0.45, 0.50, 0.90), parts={"Seat": (0.45, 0.45, 0.04), "Leg_FL": (0.04, 0.04, 0.45)})  # what you planned; check() compares
view(az=35, el=18, lens=70, aspect=1.33)   # az 0=front, 90=right side, -35=front-left. aspect 0.8 = portrait (characters), 1.78 = long objects
studio("photo")               # photo | flatlay | light | dark | warm | dusk | outdoor | none (add your own lights)
studio("flatlay", backdrop="wood")   # lying on a table, seen from above: wood | concrete | fabric | leather | stone. Use view(az=-8..8, el=5..12)
studio("dusk", backdrop=("#D9977A", "#17384A"))   # floor colour, sky colour = gradient background
```

**Shapes**: every one is `f("Name", ..., "MaterialName")`

| Call | Use it for |
| --- | --- |
| `trace(name, edge_a, edge_b, depth, mat, view="front", power=4, at=0, press=[], ends="round")` | **first choice when you have a photo**: a solid between two edges read off the grid, e.g. the top and bottom line of a stock. Points are (x,z) for view front, (y,z) right, (x,y) top. `depth` = thickness, or `[(0, 0.030), (1, 0.040)]` along the length. `power` 2 = oval section, 4 = soft box, 9 = flat sides. `smooth=False` keeps every corner (sheet metal). `ends="cut"` = sharp sawn-off ends instead of rounded ones |
| `follow(start, end, via=None)` | **the real edge from the photo** between two points near the green line, ready for `trace`. Takes the shorter way round, or the way past `via`. `trace("Stock_Body", follow((0.21, 0.20), (0.43, 0.17)), follow((0.21, 0.16), (0.41, 0.07)), 0.044, "Walnut", power=3)` |
| `cutout((left, bottom, right, top), holes=False)` | the real silhouette inside a box of the photo, for `plate`: `o, h = cutout((-0.42, 0.18, -0.38, 0.26), holes=True); plate("Sight_Body", o, 0.012, (0,0,0), "Steel", plane="XZ", holes=h)` |
| `press=[rib(k, t0, t1, width, height), panel(k0, k1, t0, t1, height)]` | inside `trace`: ribs and fields **stamped into the surface**. `k` = 0 at edge_a, 1 at edge_b; `t` = 0..1 along. Ribs follow the curve of the part by themselves. Negative height = groove or sunk field. `side="near"` = only the side in the photo |
| `skin(name, rings, mat)` | **the most powerful tool**: a surface through your own cross-sections. `rings` = list of rings, each a list of the same number of (x,y,z) points. Compute them in a loop. For ears, stocks, hulls, blades, fenders, faces, shells |
| `mesh(name, verts, faces, mat)` | any other geometry of your own |
| `box(name, (x,y,z), at, mat, bevel=None, rot=(0,0,0), taper=1, anchor="center")` | panels, boards, housings. `taper=0.8` narrows the top |
| `cyl(name, r, h, at, mat, axis="Z", r2=None, hole=0)` | rods, discs, cones; `hole` makes rings, pipes, tyres. `axis="-Y"` points to the front |
| `ball(name, size, at, mat, power=2)` | spheres, eggs; `power=3..5` = soft pebble/box shapes |
| `lathe(name, [(r,z),...], at, mat, axis="Z", wall=0, smooth=False)` | anything turned: cups, bottles, lamps, knobs, turned legs, wheels. Profile runs bottom to top; with `axis="X"` that is towards +X, with `"-Y"` towards the front. `at` is where z=0 sits. It is solid unless you give `hole=` or `wall=`. Many small steps (barrel, lens): `round=0.0005`. `wall=0.003` = open hollow vessel. `hole=0.02` = ring with a hole through it (bezels, lens barrels). `smooth=True` = flowing curves |
| `tube(name, [(x,y,z),...], r, mat, bend=None)` | handles, cables, frames, limbs, tails, branches. `r` may be one radius per point to taper, or one `(side, up)` pair per point for oval, changing sections: fur tufts, limbs, horns, scarves. `bend=0.03` = straight pipe with rounded corners (not longer than half of the shortest stretch). `flat=(1,0.2)` = strap |
| `ring(name, radius, r, at, mat, axis="Z")` | hoops, rims, trims, tyres, O-rings. Always use this for circles, not `tube` |
| `loft(name, [(pos,width,height,centre_up),...], mat, axis="Y", power=2.6)` | car, boat, plane and animal bodies, shoes, helmets, ergonomic grips. `power` 2=oval, 4=boxy |
| `plate(name, outline, depth, at, mat, plane="XY", holes=[])` | any flat cut-out: brackets, guitar bodies, gears, logos, side panels. `plane="XZ"` faces front, `"YZ"` faces side. Holes may not overlap or reach over the edge |
| `cushion(name, (x,y,z), at, mat, puff=0.5)` | seat pads, pillows, mattresses, with piping |
| `text(name, "ABC", size, depth, at, mat, face="front", arc=None, start=90, font="sans")` | lettering. `face` = front, back, left, right, top, bottom. `on="Lens_Cone"` lays the letters onto a curved or sloping part. `arc=0.018` = round a circle with its centre at `at` (lens rings, dials); negative = readable at the bottom, with `start=-90`. Printed or engraved: `depth=0.0001` and an `ink` material. Fonts: sans bold serif script mono din |
| `knurl(name, r, h, at, mat, axis, teeth=None, kind="straight", hole=0)` | grip rings with real ridges: straight, diamond, scallop. The default is fine like on a camera. In front of an `optic` it needs `hole=` |
| `window(name, w, h, at, "Chrome", face="front", tint="#121417")` | **small framed glass windows**: viewfinder, rangefinder, gauge, display, lamp. `at` = its centre ON the surface; no hole needed. Always use it instead of flat glass or black plates: those turn into white cards |
| `optic(name, r, at, axis="-Y", coating="violet", iris=0.55)` | a real lens to look into: coated glass, black stepped barrel, aperture blades. Cameras, scopes, headlights, projectors. Quick previews show it black; the final render shows glass. Do not rebuild its glass material and do not add aperture blades of your own: they turn into a star. Change `coating`, `iris` and `bulge` only, and judge it in a final picture. `r` = the glass you see in the photo, measured on a grid crop; every ring in front of it needs `hole=` |
| `body(name, [shapes], mat, blend)` | **animals, people, hands**: one skin over `limb((x,y,z,r), (x,y,z,r), ...)`, `blob(center, size, rot)` and `carve(...)`, which flow into each other. `pair=True` mirrors a shape across x=0 |
| `eye(name, r, at, look, iris="#A8651E", pupil="round", lid="Lid", open=0.6, pair=True)` | wet eyeball with iris, pupil and eyelids. pupil: round, oval (fox), slit (cat), bar (goat). Returns a list: ball and two lids |
| `ear(name, base, tip, width, mat, cup=0.45, point=1.7, pair=True, inner="EarSkin")` | thin cupped ear |
| `head(name, "cat", eyes=((x,z),(x,z)), nose=(x,z), ears=((x,z),(x,z)), y, coat)` | **a complete animal head** (cat, fox, dog and their relatives) placed and turned by five points of the photo. Always use it for these: heads built by hand came out clearly worse. Also takes `open` (eyes 0.4-0.55), `muzzle`, `wide`, `eye_size` (1 = normal), `pupil_size`, `ear_back`, `ear_coat`, `ruff` (hair on cheeks and throat: 0.7 summer, 1.5-2 thick winter coat). No `iris=`: it is read from the photo |
| `fit("*", fur={...})` | **pulls soft bodies onto the photo**: outline and depth. After all parts, before `fur`. For animals, plush, statues, fruit; not for machines |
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
| `drape(points, to, side="front", lift=0)` | projects path points onto a surface: `tube("Smile", drape([...], "Head"), 0.003, "Dark")`. For smiles, brows, seams, trims, cables |
| `move(objs, by, rot, about)` | moves or rotates finished parts together |
| `rough_up(obj, amount, size)` | uneven surface for rock, bark, bread |
| `bounds(obj)` | real min, max, size, center. Use it instead of guessing |

Wherever a function takes an object you can give its name, a list, or a pattern with `*`: `mirror("*_L")`, `mirror("Rib_L*")`.
`loft` ends are closed for you: a narrow end becomes a point, a wide end a rounded rim that adds up to 18% of its smaller width.
`fuse` deletes its input parts, so `spec(parts=...)` must use the name of the fused result.

**Materials**: `mat("Name", kind, "#hex", rough=None, scale=1, color2=None)`

`wear` rubs bevelled edges bare and adds scuffs; `dirt` darkens crevices and the whole part a little. New and clean = 0. Realism usually needs both,
in small amounts: wear 0.15-0.3, dirt 0.2-0.4. Higher values look like a costume prop unless the photo really shows a wreck.
Kinds: wood steel blued (dark gun or tool steel) chrome aluminum iron brass gold copper paint plastic rubber glass fabric leather ceramic stone concrete brick tile plaster glow skin wax food leaf soil water paper fur ink (flat matte print, engraved letters).
Colours can blend inside one part: `mat("Fur", "fur", "#C2531E", fade=("Z", "#2A1C18", 0.10, 0.05))` turns dark between z=0.10 and z=0.05.
`fade=("T", "#F3E6D0", 0.6, 0.7)` does it along a tube, loft or skin (0 = start, 1 = end). A list of fades is allowed.
Use this for ear tips, socks, tail tips, bellies, heat-blued metal, worn or dirty edges. Never cover a tip with a second object.
**`photo=0.9`** lays the real colours of the reference photo onto the part: grain, stains, rust, coat pattern. This is the biggest step from "computer model" to "real thing".
It works when the part lies exactly on the photo (`follow`) and `reference()` found the object. Wood, leather, painted or rusty metal: 0.8-0.95. Bare or blued steel: 0.7-0.75 over a base colour like `#50535A` that is close to the lit steel in the photo. Faces that the photo does not show (top, back, underside) take over its tone by themselves: give them the SAME material as the front. Never use `paper`, `paint` or a lighter colour for the top of a steel part: it turns into a pale card.
Small modelled parts (pins, screws, swivels, buttons, levers) are erased from the photo colours under them, so nothing is seen twice: give them a material of their own without `photo`, and put them where the photo has them.
**You still see a detail of the photo beside your own part (two levers, two screws)? Then your part is in the wrong place. Read the position again off a grid crop and move it there.** Never answer with `photo=0`: the real leather, wood or steel is worth more than any single detail.
Ribs and slots stay in the photo: model them exactly on those in the photo. Never use it for glass, chrome or small loose parts.
The far side gets the plain material, only wood is mirrored to it. Wood with a large fitting or stamp in the photo: `photo_side="near"`, or it shows up on the far side too.
Fur and skin: `photo=1`; sides that the photo does not show get matching coat by themselves, in the colour of the material's hex. Blue shade and green grass light are removed by the kit. Lower `wear` and `dirt` to 0.2 when `photo` is on: the photo already has them.
Texture is included and sized for real-world metres. `scale=0.3` makes the texture finer. `paint` is glossy lacquer; add `rough=0.6` for matte.
Real colours are muted: use `#A63D2F`, not `#FF0000`; `#1E1F21`, not `#000000`; `#EDE8DD`, not `#FFFFFF`.

`references/recipes.md` has a complete worked model and the right construction for furniture, vehicles, animals, characters, buildings, plants, food, electronics and traced parts. Read the section for your subject before writing a script.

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
