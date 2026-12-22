import rss from '@astrojs/rss';
import { getCollection } from 'astro:content';
import { site } from '../site';

export const GET = async (context) =>
  rss({
    title: site.name,
    description: site.description,
    site: context.site,
    items: (await getCollection('posts'))
      .sort((a, b) => b.data.date - a.data.date)
      .map((p) => ({
        title: p.data.title,
        description: p.data.description,
        pubDate: p.data.date,
        link: `/posts/${p.id}/`,
      })),
  });
