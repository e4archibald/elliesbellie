import type { APIRoute } from 'astro';
import { allEntries, drawers } from '../lib/entries';
import { url } from '../lib/site';

/**
 * Every page worth finding, for search engines. Made from the entries, so a
 * new one is listed as soon as it is published. A category with nothing in it
 * is left out until it has something to show.
 */
export const GET: APIRoute = async ({ site }) => {
  const origin = site ?? new URL('https://example.com');
  const entries = await allEntries();
  const filled = (await drawers()).filter(({ count }) => count > 0);

  const paths = [
    '/',
    '/log/',
    '/about/',
    ...filled.map(({ category }) => `/c/${category.slug}/`),
    ...entries.map((e) => `/log/${e.id}/`),
  ];

  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${paths.map((path) => `  <url><loc>${new URL(url(path), origin).href}</loc></url>`).join('\n')}
</urlset>
`;

  return new Response(xml, {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
};
