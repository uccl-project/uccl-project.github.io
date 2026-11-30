## UCCL Website

### DistML Course

All course source lives in
[`uccl/distml-course`](https://github.com/uccl-project/uccl/tree/main/distml-course).
This repository publishes it at <https://uccl-project.github.io/distml/> alongside
the blog. Edit chapters, styles, components, figures, and code in UCCL.

Deployment checks the latest `uccl/main` for `distml-course/`. When present, it
builds the standalone course, copies its output to `dist/distml/`, combines the
sitemaps, and rebuilds global search. When the directory is absent, it skips the
course steps and builds and publishes the normal website. An existing course
that fails to build still fails the deployment, leaving the published site unchanged.
Course builds on `uccl/main` request publication through a `distml-updated`
repository dispatch. Website pushes to `main` and manual runs of **Deploy Astro
to GitHub Pages** also run this deployment. Dispatch payloads cannot select
another source branch. The normal website's `pnpm build` has no course dependency.

For local course development, run from the UCCL repository root:

```sh
cd distml-course
pnpm --dir webs install --frozen-lockfile
pnpm --dir webs dev
```

Open `http://127.0.0.1:4322/distml/`. Course content and styling updates reload
automatically. The website repository is not needed for this preview.

For a combined preview, run from the website repository root with both
repositories next to each other:

```sh
pnpm --dir ../uccl/distml-course/webs install --frozen-lockfile
pnpm --dir ../uccl/distml-course/webs build
pnpm install --frozen-lockfile
pnpm build
node scripts/assemble-distml.mjs ../uccl/distml-course/dist
pnpm preview --host 127.0.0.1 --port 4322
```

Open `http://127.0.0.1:4322/distml/`. For course-only development, see the
[authoring guide](https://github.com/uccl-project/uccl/blob/main/distml-course/README.md).

Merge the website integration first, then run the course PR's **Website
integration** check before merging the course. The website publishes normally
until `distml-course/` reaches `uccl/main` and its successful checks request
deployment. Course PR checks only build a preview artifact; they do not publish.

### GitHub Pages setup

Set this repository's **Settings → Pages → Build and deployment → Source** to
**GitHub Actions**. If the `github-pages` environment restricts deployment branches,
allow `main`. The workflow uploads the combined site as a Pages artifact and
deploys it with GitHub's built-in token and OpenID Connect identity. Only the
deployment job has `pages: write` and `id-token: write`; no `GH_PAT` publishing
secret or push to `gh-pages` is needed.

After changing the source and merging the workflow, run **Deploy Astro to GitHub
Pages** on `main` if a new run has not already started. A successful build alone
does not publish; the separate `deploy` job must also succeed.

The separate `DISTML_WEBSITE_DISPATCH_TOKEN` secret still belongs in **uccl**.
It authorizes cross-repository deployment requests and only needs Contents
read/write for this website repository, plus required Metadata read.

### Deploy and Test on a Local Mac

```shell
brew update
brew install node pnpm
pnpm install
pnpm run dev
```

### Blog feeds

The header's RSS icon links to [`/rss.xml`](https://uccl-project.github.io/rss.xml).
An Atom feed is also available at [`/atom.xml`](https://uccl-project.github.io/atom.xml).
Paste either URL into a feed reader to subscribe; both formats are advertised
in every blog page's HTML for automatic discovery.

Both feeds are generated from `src/content/posts/` during `pnpm build` and
published by the existing Pages workflow. They include all blog posts, newest
first, with summaries and links to the full articles; the About Us page is excluded.
New posts appear when the next website build is published. Atom entries use
`lastModified` when present, otherwise `pubDate`, for their update timestamp.

### Blog Tricks

* href your website url in the author list so readers can contact
* Using reference [^1] and in the blog main text and reference (only work in markdown)
* Using \`\<code\>\` and \```cpp \<lines-of-code\>\``` for code formating
* Using \*\*\<text\>\*\* for bold
