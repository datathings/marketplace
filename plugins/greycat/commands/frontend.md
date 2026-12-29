---
name: frontend
description: Comprehensive GreyCat frontend review — correctness, the one stack (Vite+, TypeScript 7, Web Awesome, the GreyCat SDK and nothing else), performance, Lighthouse/SEO, type safety, and testing
argument-hint: "[lens ...] | help"
allowed-tools: Bash, Read, Grep, Glob, Task
---

# Frontend Review

**Purpose**: the single hub for GreyCat web-UI quality. **Companion**: for GCL backend quality use `/greycat:backend`.

---

## Scope — arguments: `$ARGUMENTS`

Default = **everything**. No upfront questions — resolve the scope from the arguments above and go.

- **Empty** → run every lens.
- **`help`** → print the lens table and **stop**.
- **One or more keywords** → run only those sections. **Unknown keyword** → print the table, point out the bad keyword, and stop.

| Keyword | Lens (checklist §) |
|---------|--------------------|
| `stack` | §1 Dependencies: the four packages, nothing else |
| `layout` | §2 Layout & config |
| `ts` | §3 TypeScript quality, codegen freshness, SDK-derived strings |
| `components` | §4 JSX, Web Awesome, theming, icons |
| `init` | §5 Init / login gate |
| `perf` | §6 Performance |
| `lighthouse` | §7 Lighthouse audit (skipped when its prerequisites are missing) |
| `seo` | §8 SEO + LLM discoverability |
| `testing` | §9 Checks and tests |

Any lens not run must appear in the Output as `SKIPPED: <reason>`, never silently omitted.

---

## The stack (the baseline this review checks against)

Four packages, and nothing else:

| Package | Role |
|---------|------|
| `vite-plus` | **Vite+** (`vp`): install, format, lint, type-check, test, build `app/` → `webroot/` |
| `typescript` 7 | the language, with JSX for the markup |
| `@awesome.me/webawesome` | every visual element (`wa-*`), layout utilities, icons, `--wa-*` design tokens |
| `@greycat/web` | the **GreyCat SDK**: `@greycat/web/sdk` (typed backend calls), its JSX runtime (JSX makes DOM elements), `@greycat/web/vite-plugin`. Comes from the `sdk_web` library: `"file:./lib/sdk_web"` |

**Read `lib/std/skills/reference/webapp.md` first** (`~/.greycat/lib/std/skills/reference/webapp.md` when the project has none): config files, layout, login gate and component examples. This review checks against it. When that guide still shows Lit, the project's `std` is older than this stack: follow the table above, and suggest `greycat install --bump`.

---

## How to run this review

Reason about *why* a rule exists before flagging: a violation you can't tie to a broken render, a blank page, a 422, a leaked dependency or a Lighthouse regression is not a finding. With multi-agent orchestration on, run one agent per in-scope lens, have a second one confirm CRITICAL/HIGH findings against the served app or the actual config, then write one report. Otherwise walk the checklist in one pass.

---

## Checklist

### 1. Stack
- `dependencies` and `devDependencies` hold the four packages above. `@playwright/test` is the one accepted addition, for browser tests
- Everything else is a finding, with its replacement from "Moving off the old stack" in `/greycat:upgrade`: Lit, Shoelace, lucide, React, a router, a state, i18n, CSS, chart or utility library
- `autoInstallPeers: false` in `pnpm-workspace.yaml`, or pnpm installs Shoelace, d3, echarts and maplibre as peers of `@greycat/web`
- `sdk_web` is pinned next to `std` in `project.gcl`, on the same branch
```bash
node -e 'const p=require("./package.json"),ok=["vite-plus","typescript","@awesome.me/webawesome","@greycat/web","@playwright/test"];for(const d of Object.keys({...p.dependencies,...p.devDependencies}))if(!ok.includes(d))console.log("⚠ off-stack dependency:",d)'
grep -q '"@greycat/web": "file:./lib/sdk_web"' package.json || echo "⚠ @greycat/web does not come from the sdk_web library"
grep -q '@library("sdk_web"' project.gcl || echo "⚠ sdk_web missing: greycat install sdk_web"
grep -q 'autoInstallPeers: false' pnpm-workspace.yaml || echo "⚠ autoInstallPeers: false missing in pnpm-workspace.yaml"
grep -rnE "from ['\"](lit|lucide|react|@shoelace|@greycat/web['\"])" app/ && echo "⚠ off-stack import"
```

### 2. Layout & config
- The frontend lives in `app/`: `pages/` (one `index.html` + `index.tsx` per page, URL == path), `components/`, `public/`, `session.tsx`, `web-awesome.d.ts`, `theme.css`. `src/` is the backend; `app/` is never in a GreyCat pragma
- `vite.config.ts`: `root: "app/pages"`, `base: "./"`, `appType: "mpa"`, `outDir` on `webroot/`, `emptyOutDir: true`, the `greycat()` plugin, `lint.options` with `typeAware` and `typeCheck`
- Every page's `index.html` is in `build.rollupOptions.input`: Vite does not discover extra pages
- `~` is declared in `tsconfig.json`; imports use `~/components/x`, never `../../`
- `.gitignore` holds `node_modules/`, `webroot/`, `lib/`, `project.d.ts`: `vp check` reads every file it does not list

### 3. TypeScript
- `"jsx": "react-jsx"`, `"jsxImportSource": "@greycat/web"`, `"strict": true`, `project.d.ts` in `include`; no `experimentalDecorators`, no `baseUrl` (TypeScript 7 rejects it)
- No `any`; no hand-written `interface` that mirrors a GreyCat type, `project.d.ts` declares them all
- `project.d.ts` is not edited by hand, and is regenerated (`greycat codegen ts`) after every type or `@expose` change: a stale client gets **HTTP 422**
- Backend strings come from the SDK: `gc.project.Status.active.key`, not `"active"`. Never touch `gc.<module>.*` at import time, only after init

### 4. Components
- A component is a function returning an element, in its own `.tsx` file. No custom element, no class, no shadow root of the app's own
- JSX runs **once**. An update keeps the element and sets its properties, or swaps the part with `replaceChildren` / `replaceWith`. Code that changes a variable and expects the page to follow is a bug
- Props are properties: an attribute without one needs `attr:` (`attr:aria-label`, `attr:data-id`), `className` and not `class`, or it is dropped silently
- Event props use the exact event name. Web Awesome form controls emit native `input` / `change`: `onwa-change` binds nothing and no check reports it
- Web Awesome components are imported **one by one** (`@awesome.me/webawesome/dist/components/button/button.js`)
- Styles: `webawesome.css`, then `~/theme.css` (tokens and page reset only), then one CSS file per component, its rules nested under the component's class. Layout uses the `wa-stack`, `wa-cluster`, `wa-grid` utilities first
- Colors, spacing, radii and type sizes come from `--wa-*` tokens; light/dark is a class on `<html>`
- Icons are `<wa-icon>` served by the app (`setIconPath("/icons")`), not by the Font Awesome CDN
```bash
grep -rnE "onwa-(change|input)=" app/ && echo "⚠ no such event on form controls: use onchange / oninput"
grep -rnE "\sclass=" app/ --include="*.tsx" && echo "⚠ class is not a prop: use className"
grep -rnE "#[0-9a-fA-F]{3,8}\b" app/ --include="*.css" --include="*.tsx" | grep -v theme.css && echo "⚠ raw color outside theme.css"
grep -rq "wa-icon" app/ && ! grep -rq "setIconPath\|registerIconLibrary" app/ && echo "⚠ icons load from the Font Awesome CDN"
grep -rnE "innerHTML|insertAdjacentHTML" app/ && echo "⚠ raw HTML: check for injection"
```

### 5. Init / login gate (CRITICAL ordering)
`gc.sdk.init()` loads the ABI over an authenticated endpoint. Every page goes through the one gate of `app/session.tsx`: init with no args, on failure a login form then `gc.sdk.init({ auth })`, and only then the view. No `gc.<module>.*` call runs before it, and no endpoint is made `@permission("public")` to skip login in development.
```bash
for f in $(find app/pages -name "index.tsx"); do grep -q "~/session" "$f" || echo "⚠ $f does not go through session.tsx"; done
```

### 6. Performance
- Paginate or window lists of thousands of rows; build a list once and swap it in, instead of appending row by row
- Load a heavy view with a dynamic `import()`; pages are split already
- Reserve the size of what loads late, to avoid layout shift

### 7. Lighthouse (performance · SEO · accessibility · best practices)
Needs the `lighthouse` CLI on PATH, never a project dependency, **and** a served app. When either is missing, report `SKIPPED: <what is missing>`. Target **≥ 90** in each category, on mobile (the default, the harder one) **and** desktop:
```bash
lighthouse http://localhost:8080 --only-categories=performance,accessibility,best-practices,seo
lighthouse http://localhost:8080 --preset=desktop --only-categories=performance,accessibility,best-practices,seo
```

### 8. SEO + LLM discoverability
- **Head** of each `index.html`: `<html lang>`, unique `<title>`, `<meta name="description">`, canonical link, Open Graph + Twitter Card, `theme-color`, `viewport`, JSON-LD
- Pages are filled by script behind a login: text a crawler that runs none must see goes in `index.html`
- **Semantics**: landmarks, heading order, `alt`, ARIA labels. **Responsive**: no fixed page width, no horizontal scroll at 360px, tap targets ≥ 24px
- `sitemap.xml` and `robots.txt` come from the `greycat({ hostname })` plugin; **`llms.txt`** and a web manifest from `app/public/`
```bash
for f in $(find app/pages -name "index.html"); do grep -q '<meta name="description"' "$f" || echo "⚠ $f: no meta description"; done
```

### 9. Checks and tests
- `greycat codegen ts && vp check && vp build` passes: format, lint, types, bundle. This is the baseline gate
- Unit tests, when there are some, run with `vp test`, which ships with Vite+. Browser tests follow `lib/std/skills/reference/webapp-tests.md`. Do not flag their absence

---

## Output

One line of scope: lenses run, and each lens not run as `SKIPPED: <reason>`. Then findings by severity:

- **CRITICAL**: a `gc.<module>.*` call before init resolves, raw HTML from data, an endpoint made public to skip login
- **HIGH**: an off-stack dependency, `@greycat/web` not from `sdk_web`, `autoInstallPeers: false` missing, a page missing from `rollupOptions.input`, a dead event handler, code expecting a re-render, a Lighthouse category < 90
- **MEDIUM**: `any` or mirrored types, stale `project.d.ts`, raw colors or sizes, whole-bundle Web Awesome import, CDN icons, missing meta description or `llms.txt`
- **LOW**: relative imports instead of `~`, style inconsistency
