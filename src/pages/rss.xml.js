import rss from "@astrojs/rss";
import {
  escapeXml,
  FEED_DESCRIPTION,
  FEED_TITLE,
  getFeedEntries,
} from "@utils/feeds";

export async function GET(context) {
  const entries = await getFeedEntries(context.site);

  return rss({
    title: FEED_TITLE,
    description: FEED_DESCRIPTION,
    site: context.site,
    xmlns: { atom: "http://www.w3.org/2005/Atom" },
    customData: `<language>en-US</language>
      <atom:link href="${escapeXml(new URL("/rss.xml", context.site).href)}" rel="self" type="application/rss+xml" />`,
    items: entries.map(({ title, description, link, pubDate, categories }) => ({
      title,
      description,
      link,
      pubDate,
      categories,
    })),
  });
}
