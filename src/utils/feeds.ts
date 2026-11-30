import { getCollection } from "astro:content";
import { SITE_TITLE } from "@consts";

export const FEED_TITLE = `${SITE_TITLE} Blog`;
export const FEED_DESCRIPTION =
  "Updates on GPU communication, distributed ML systems, and the UCCL project.";

export async function getFeedEntries(site: URL | undefined) {
  if (!site) throw new Error("A site URL is required to generate blog feeds.");

  const posts = await getCollection("posts");
  return posts
    .filter((post) => post.slug !== "about-us")
    .sort((a, b) => b.data.pubDate.valueOf() - a.data.pubDate.valueOf())
    .map((post) => {
      const updated = new Date(post.data.lastModified ?? post.data.pubDate);
      if (Number.isNaN(updated.valueOf())) {
        throw new Error(`Invalid lastModified date in ${post.slug}`);
      }
      return {
        title: post.data.title,
        description: post.data.description,
        link: new URL(`/posts/${post.slug}/`, site).href,
        pubDate: post.data.pubDate,
        updated,
        author: post.data.author,
        categories: post.data.tags,
      };
    });
}

export function escapeXml(value: string) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}
