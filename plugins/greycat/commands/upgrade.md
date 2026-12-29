---
name: upgrade
description: Upgrade GreyCat libraries AND the frontend packages to latest, then lint + test and fix all issues in back and front
allowed-tools: Bash(*), Read, Edit, Grep, Task
---

# Upgrade GreyCat + Frontend

**Purpose**: Upgrade **both ends' dependencies** to latest, then **lint + test both ends and fix every failure the upgrade surfaces until green**:
1. **Backend** — every `@library` in `project.gcl` to the newest release of its branch, with `greycat install --bump=latest`.
2. **Frontend** — the frontend packages, after moving a project off the old stack.
3. **Verify + fix** — backend `greycat lint` + `greycat test`; frontend `vp check` + `vp build`. Fix all lint/type/test failures the upgrade introduced in **both** back and front, re-running after each fix until everything passes.

**Run When**: Monthly maintenance, before major releases, on announced breaking changes.

## Two tracks, in order

The **backend track** (bump `@library` → `greycat install` → `greycat fmt --mode=check` + `lint` → `greycat test` → fix loop) and the **frontend track** (`vp update` → `greycat codegen ts` → `vp check` → `vp build` → fix loop) run one after the other: the frontend takes its SDK and its types from the libraries the backend track installs.

---

## Libraries

**Core**: `std` (required), `explorer` (dev UI).
**Other published**: `ai`, `algebra`, `kafka`, `mqtt`, `opcua`, `ftp`, `ssh`, `osm`, `useragent`, `finance`, `powerflow`, `powergrid` (successor to `powerflow`), `text_search`, `fcs`, and Pro-licensed `ifc`, `sql`, `openid`.

> S3 access is the `s3` library: `greycat install s3`.
> Never look a version up with `curl` and write it with `sed`: `greycat install --bump` picks the registry of the project and rewrites every pin at once.

---

## Backend Step 1: Preview

```bash
greycat install --bump=latest --dry-run    # prints `update <lib> <old> -> <new>`; project.gcl is not touched
```

`--bump=latest` takes the newest release of the branch each pin already names (`-dev`, `-stable`), any major.minor. `--bump` alone stays within the declared major.minor. Add `--branch=<name>` only when the user asks to change branch.

No `update` line → the backend is up to date: skip to the frontend track.

## Backend Step 2: Confirm (AskUserQuestion)

Show the preview as a table, then ask: **A)** Yes, update all (Recommended) · **B)** Stay within the current major.minor (`--bump`) · **C)** Cancel. Point out any library whose major changes.

## Backend Step 3: Bump and install

```bash
greycat install --bump=latest              # rewrites the pins in project.gcl, then installs them
```

## Backend Step 4: Verify + fix

```bash
greycat fmt --mode=check
greycat lint
greycat test
```

**Fix loop**: the upgrade CAN break backend code (renamed/removed fns, changed signatures, deprecated decorators). Don't stop at reporting — **fix every lint/test failure**, re-running `greycat lint && greycat test` until both pass. See "Migration of breaking changes" and "Troubleshooting" for common patterns and single-lib rollback.

## ⚠ Backend Step 5: Persisted schema check

Library upgrades can change persisted-type shapes. If `gcdata/` holds data from the previous version, the server may refuse to start on a schema mismatch — **NO automatic migration**.
1. `./bin/greycat serve` — try startup; abort if it errors on schema.
2. If schema rejects:
   - **Dev**: stop server, `rm -rf gcdata`, replay importers.
   - **Prod**: `mv gcdata gcdata_bk_<ts>`, re-import, then `./bin/greycat defrag`.
3. After replays: `./bin/greycat defrag` to reclaim storage.

See `/greycat:migrate` Operation A and D for the full safe-rollback flow.

### Adding new libraries
1. Run `greycat install kafka`: it writes the `@library` pragma, on the branch of the `std` pin, and installs the library.
2. Verify: `ls lib/ | grep kafka`, `greycat lint`, `greycat run`.

---

## Frontend Step 6: upgrade + fix

Skip it when the project has no frontend (`app/`, or `frontend/` on the old stack). The stack is **Vite+, TypeScript 7, Web Awesome and the GreyCat SDK, nothing else**; `lib/std/skills/reference/webapp.md` holds the reference `package.json` and config. A project with any other dependency goes through [Moving off the old stack](#moving-off-the-old-stack) first.

`@greycat/web` needs no bump: it is `file:./lib/sdk_web`, and Step 3 moved `sdk_web` with `std`.

```bash
vp update --latest        # vite-plus, typescript, @awesome.me/webawesome
vp install
greycat codegen ts        # regenerate the typed client against the upgraded backend
vp check --fix            # format, lint, types
vp build
```

**Fix loop**: fix every `vp check` / `vp build` failure and re-run until both pass, then open each page with `greycat dev`. A renamed Web Awesome event or slot shows in no check.

### Moving off the old stack

A one-time migration, for a project that has `lit`, `@shoelace-style/shoelace`, `lucide-static`, a `frontend/` directory, or `@greycat/web` pinned to a tarball URL. Show the user what will change and confirm (AskUserQuestion) before starting. Work on a branch, page by page.

| Old | Now |
|-----|-----|
| `frontend/`, `frontend/routes/` | `app/`, `app/pages/` (`git mv`) |
| `@greycat/web` tarball from `get.greycat.io` | `greycat install sdk_web`, then `"@greycat/web": "file:./lib/sdk_web"` |
| `LitElement` root of a page | `index.tsx` calling `start(...)` of `app/session.tsx` |
| `LitElement` component, `@property` | a function returning an element, its parameters |
| `@state` + `render()` | keep the element, set its properties, or `replaceChildren` |
| ``html`<x .p=${v} @click=${f}>` `` | `<x p={v} onclick={f} />` |
| `static styles` | a `.css` file next to the component, nested under its class |
| `disconnectedCallback` | nothing: a page change unloads the document |
| `experimentalDecorators`, `useDefineForClassFields` | `"jsx": "react-jsx"`, `"jsxImportSource": "@greycat/web"` |
| `lucide-static`, `icons.ts` | `<wa-icon>`, served by the app (`setIconPath`) |
| Shoelace `sl-*` | Web Awesome `wa-*`: [migration guide](https://webawesome.com/docs/resources/migrating-from-shoelace/) |
| `gui-*` components of `@greycat/web` | Web Awesome, or a plain `<table>` |
| Vitest, ESLint, Prettier, `tsc` scripts | `vp test`, `vp check` |
| `i18next`, `moment`, `lodash`, ... | the browser: `Intl`, `structuredClone`, `Map.groupBy`, ... |
| `chart.js`, `d3`, `maplibre-gl` | no replacement in the stack for a rich chart or a map: a simple chart is an `<svg>` in JSX. Ask the user before dropping a view that needs more |

Shoelace events that became native names (`sl-change` → `change`) and `variant="primary"` (now `brand`) fail silently: click through each migrated page. The migration is done when the `stack` lens of `/greycat:frontend` reports nothing.

---

## Channels

A pin names its branch in its suffix (`-dev`, `-stable`), and a bump stays on it. To move the whole project onto another branch:

```bash
greycat install --bump=latest --branch=stable --dry-run    # preview, then again without --dry-run
```

⚠ Read the preview first: `stable` can be an older major than `dev` (`9.0.x-dev -> 8.4.x-stable`), which is a downgrade. An older GreyCat may not open a store written by a newer one, so do not run it on a project with data.

---

## Troubleshooting

### Lint fails after update
- Check https://doc.greycat.io/changelog for breaking changes.
- Save output: `greycat lint 2>&1 | tee lint-errors.txt`
- Common patterns: function renamed/removed, signature changed, decorator deprecated.
- **Rollback**: `git checkout project.gcl && greycat install && greycat lint`
- **Incremental**: `greycat install <name>@<version>` for ONE lib at a time, lint between each.

### Fetch fails
```bash
greycat install --bump=latest --dry-run --log=trace
```

### Install fails
```bash
rm -rf lib/ && greycat install
df -h .                 # disk space
ls -la lib/             # permissions
```

---

## Migration of breaking changes

```bash
# Find deprecated usage
grep -r "DataService::parse" src/ --include="*.gcl"

# Replace
find src/ -name "*.gcl" -exec sed -i 's/DataService::parse/DataService::parseString/g' {} \;

# Verify
greycat lint && greycat test

# Commit
git add project.gcl lib/
git commit -m "Update GreyCat libraries

- std: <old> → <new>
- ...

Breaking changes:
- ..."
```

---

## Notes

- **Bump FIRST, then fix**: bumps are mechanical; this command does **not** stop there — it lints, tests, and **fixes all resulting breakage** in both back and front until green.
- **`greycat --version` = `0.0.0`** on dev builds — not a bug, treat as "latest".
- **gcdata NOT auto-migrated** on schema drift — see "Persisted schema check".
- **Rollback**: `git checkout project.gcl` for code; for prod data, rely on `gcdata_bk_*` rotation.

---

## Verify (both ends green)

**Backend**:
```bash
grep '@library(' project.gcl   # versions bumped
ls -la lib/                    # installed
greycat fmt --mode=check  # formatting
greycat lint              # syntax/types
greycat test                   # tests
greycat serve                  # runtime
```

**Frontend** (if `app/` exists):
```bash
vp check                       # format, lint, types
vp build                       # production build
```

**Definition of done**: `greycat lint && greycat test` and `vp check && vp build` pass with no upgrade-introduced failures remaining.
