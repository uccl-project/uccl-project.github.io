import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { resolve, join } from "node:path";
import { createIndex } from "pagefind";

// Run after both Astro builds. The website owns the combined Pages deployment.
const courseDist = resolve(process.argv[2] ?? "../uccl/distml-course/dist");
const siteDist = resolve("dist");
const destination = join(siteDist, "distml");
if (courseDist === destination || courseDist.startsWith(`${siteDist}/`)) {
  throw new Error("The course build must be outside the website output directory.");
}
await readFile(join(courseDist, "index.html"));
await readFile(join(siteDist, "index.html"));
const courseIndex = await readFile(join(courseDist, "sitemap-index.xml"), "utf8");
const sitemapURLs = [...courseIndex.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
if (!sitemapURLs.length || sitemapURLs.some((url) => !url.startsWith("https://uccl-project.github.io/distml/"))) {
  throw new Error("Course sitemaps must use the /distml/ deployment base.");
}
let siteIndex = await readFile(join(siteDist, "sitemap-index.xml"), "utf8");
if (!siteIndex.includes("</sitemapindex>")) throw new Error("Missing website sitemap index.");

await rm(destination, { recursive: true, force: true });
await mkdir(destination, { recursive: true });
await cp(courseDist, destination, { recursive: true });
if (process.env.DISTML_SOURCE_SHA) {
  await writeFile(join(destination, "source.json"), JSON.stringify({
    repository: "uccl-project/uccl", ref: "main", commit: process.env.DISTML_SOURCE_SHA,
  }, null, 2) + "\n");
}
const entries = sitemapURLs.filter((url) => !siteIndex.includes(`<loc>${url}</loc>`))
  .map((url) => `<sitemap><loc>${url}</loc></sitemap>`).join("");
await writeFile(join(siteDist, "sitemap-index.xml"),
  siteIndex.replace("</sitemapindex>", `${entries}</sitemapindex>`));

// Rebuild global search after copying the course; keep /distml/pagefind intact.
const { index, errors } = await createIndex({});
if (!index || errors.length) throw new Error(`Pagefind initialization failed: ${errors.join("; ")}`);
try {
  const result = await index.addDirectory({ path: siteDist });
  if (result.errors.length) throw new Error(result.errors.join("; "));
  await rm(join(siteDist, "pagefind"), { recursive: true, force: true });
  const output = await index.writeFiles({ outputPath: join(siteDist, "pagefind") });
  if (output.errors.length) throw new Error(output.errors.join("; "));
  console.log(`Assembled /distml/ and indexed ${result.page_count} website and course pages.`);
} finally {
  await index.deleteIndex();
}
