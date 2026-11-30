import type { APIRoute } from "astro";
import {
  escapeXml,
  FEED_DESCRIPTION,
  FEED_TITLE,
  getFeedEntries,
} from "@utils/feeds";

export const GET: APIRoute = async ({ site }) => {
  const entries = await getFeedEntries(site);
  const feedUrl = escapeXml(new URL("/atom.xml", site).href);
  const updated = new Date(
    Math.max(0, ...entries.map((entry) => entry.updated.valueOf())),
  ).toISOString();

  const body = `<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xml:lang="en-US">
  <title>${escapeXml(FEED_TITLE)}</title>
  <subtitle>${escapeXml(FEED_DESCRIPTION)}</subtitle>
  <id>${feedUrl}</id>
  <link href="${feedUrl}" rel="self" type="application/atom+xml" />
  <link href="${escapeXml(new URL("/", site).href)}" rel="alternate" type="text/html" />
  <updated>${updated}</updated>
  <author><name>UCCL community</name></author>
${entries
  .map(
    (entry) => `  <entry>
    <title>${escapeXml(entry.title)}</title>
    <id>${escapeXml(entry.link)}</id>
    <link href="${escapeXml(entry.link)}" rel="alternate" type="text/html" />
    <published>${entry.pubDate.toISOString()}</published>
    <updated>${entry.updated.toISOString()}</updated>
    <author><name>${escapeXml(entry.author)}</name></author>
    <summary type="text">${escapeXml(entry.description)}</summary>
  </entry>`,
  )
  .join("\n")}
</feed>`;

  return new Response(body, {
    headers: { "Content-Type": "application/atom+xml; charset=utf-8" },
  });
};
