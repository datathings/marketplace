---
name: greycat
description: Builds, runs, and edits GreyCat projects. GreyCat is a statically-typed language plus runtime for graph-persistent, time-series-aware applications. Use when reading or writing `.gcl` source, when the user mentions GreyCat / project.gcl / nodeTime / nodeList / nodeIndex / nodeGeo / @expose / @library, or when the task involves running `greycat <command>`, deploying a project, or reasoning about gcdata/, lib/, files/, webroot/.
---

# GreyCat

This plugin holds no GreyCat documentation of its own. The full skill is installed with GreyCat, so it always matches the version the project runs. GreyCat changes between versions, and guessing from memory or from another language gives wrong code.

**Before any GreyCat work, read the first of these files that exists**, then follow it, opening the `reference/` files it lists for the task:

1. `<project>/lib/std/skills/SKILL.md`, where `<project>` is the directory of `project.gcl`
2. `$GREYCAT_HOME/lib/std/skills/SKILL.md`, `~/.greycat/lib/std/skills/SKILL.md` when `GREYCAT_HOME` is unset

Its links are relative to its own directory.

- **`project.gcl` exists but `lib/std/` does not**: run `greycat install` in the project first. The global copy may be of another version than the one the project pins.
- **Neither file exists**: GreyCat is not installed, or is too old to ship its skill. Say so and ask the user to install or upgrade it (https://greycat.io) rather than writing GreyCat code without the skill.
- **Another library** (`@library("<name>", ...)`): read `<project>/lib/<name>/skills/SKILL.md` when it exists before writing code against it.
