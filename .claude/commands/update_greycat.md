---
description: Pull latest upstream greycat and upgrade the greycat-c skill
allowed-tools: Bash(*), Read, Edit, Write, Grep, Glob, Task
---

# Upgrade the GreyCat C Skill

Syncs the **greycat-c** skill with the C headers of the upstream `../greycat` checkout.

The **greycat** skill needs no sync: `plugins/greycat/skills/greycat/SKILL.md` only sends the agent to
the skill installed with GreyCat (`lib/std/skills/`), which is maintained in the GreyCat repository.
Never copy its content here.

**All paths below are relative to the marketplace repo root** (where this command is run).
`../greycat` resolves to the sibling GreyCat checkout (a git repo).

```bash
git -C ../greycat pull
cat ../greycat/VERSION   # the SDK version string used below
```

**Headers (source of truth):** `../greycat/core/include/` (`greycat.h` + `gc/*.h`)
**Docs:** `./plugins/greycat-c/skills/greycat-c/` (`SKILL.md` and `references/`)

## 1. Record Old Version

Read `./plugins/greycat-c/skills/greycat-c/SKILL.md` and note the currently documented
`SDK X.X` version — the baseline for the diff summary reported back to the user. The new
version is the value from `../greycat/VERSION` (above).

## 2. Analyze Headers & Update Docs (subagent)

**Dispatch a `general-purpose` subagent** via the `Task` tool for the header analysis and doc
rewrite — this keeps the large header content out of the main context.

Provide the subagent with:
- Header path: `../greycat/core/include/` (`greycat.h` and everything under `gc/`)
- Existing skill docs path: `./plugins/greycat-c/skills/greycat-c/`
- Old version (from 1) and new version (from `../greycat/VERSION`)

The subagent should:

**Analyze the headers** — extract and categorize all public API elements:
- Function prototypes: name, return type, parameters (types + names)
- `typedef`s and `struct` definitions with all fields
- `enum` types and their values
- Preprocessor macros (`#define`) that are part of the public API
- Deprecation markers (`__attribute__((deprecated))`, comments, naming conventions)

**Diff against existing documentation:**
- New symbols not yet documented
- Removed symbols still present in the docs
- Signature changes (parameter type/name/order, return type)
- New types, enums, or macros

**Update `references/*.md`** — keep the existing grouping (core, collections, memory/text,
runtime/storage, services, plugin development, standard library); add new groups only if the
SDK gained a new domain:
- Add entries for new functions/types/macros
- Update changed signatures **exactly** as they appear in the header
- Remove entries for symbols no longer in the header

**Update `SKILL.md`:**
- Keep it **concise and dense** — it is always loaded into context; full API details belong
  in `references/`
- Update the `Tracks SDK X.X` marker to the new version
- Update any function/type counts in the overview if they changed
- Note breaking changes or major new capabilities in "Key Considerations"

**The subagent returns a summary** of: symbols added, removed, signatures changed, and any
breaking changes — for the main context to report to the user.

## 3. Bump plugin.json (if needed)

`./plugins/greycat-c/.claude-plugin/plugin.json` carries the **plugin's own** semantic
version (independent of the SDK version). Bump it if the docs changed materially; otherwise
leave it. Do **not** overwrite it with the SDK version — they are different numbers.

## Success Criteria

- [ ] greycat-c docs reflect the current `../greycat/core/include/` headers (all new symbols
      documented, removed symbols deleted, signatures exact)
- [ ] `SKILL.md` `Tracks SDK X.X` matches `../greycat/VERSION`
