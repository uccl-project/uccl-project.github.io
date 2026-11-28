## UCCL Website

### DistML Course

All course source lives in
[`uccl/distml-course`](https://github.com/uccl-project/uccl/tree/main/distml-course).
This repository publishes it at <https://uccl-project.github.io/distml/> alongside
the blog. Edit chapters, styles, components, figures, and code in UCCL.

Deployment builds the latest `main` from both repositories, copies the standalone
course output to `dist/distml/`, combines the sitemaps, and rebuilds global search.
Course builds on `uccl/main` request publication through a `distml-updated`
repository dispatch. Website pushes to `main` and manual runs of **Deploy Astro
to GitHub Pages** also rebuild both projects. Dispatch payloads cannot select
another source branch. A failed build leaves the published site unchanged.

For a local combined preview, with the repositories next to each other:

```sh
pnpm --dir ../uccl/distml-course install --frozen-lockfile
pnpm --dir ../uccl/distml-course build
pnpm install --frozen-lockfile
pnpm build
node scripts/assemble-distml.mjs ../uccl/distml-course/dist
pnpm preview --host 127.0.0.1 --port 4322
```

Open `http://127.0.0.1:4322/distml/`. For course-only development, see the
[authoring guide](https://github.com/uccl-project/uccl/blob/main/distml-course/README.md).

Land `distml-course/` on `uccl/main` before merging this deployment change. Until this workflow reaches
`main`, course dispatches have no listener; merging this change then publishes
the course. The website retains its existing `GH_PAT` deployment secret. The
separate `DISTML_WEBSITE_DISPATCH_TOKEN` secret belongs in **uccl**, and only needs
Contents read/write for this website repository, plus required Metadata read.

### Deploy and Test on a Local Mac

```shell
brew update
brew install node pnpm
pnpm install
pnpm run dev
```

### Blog Tricks

* href your website url in the author list so readers can contact
* Using reference [^1] and in the blog main text and reference (only work in markdown)
* Using \`\<code\>\` and \```cpp \<lines-of-code\>\``` for code formating
* Using \*\*\<text\>\*\* for bold
