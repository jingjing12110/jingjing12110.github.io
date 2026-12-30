import {posts} from '../lib/hub';
import {indexable} from '../lib/visibility';

export function GET({site}) {
  const paths = [
    '/', '/group/', '/join-us/', '/hub/', '/research-lab/Lab.html',
    ...posts.filter(item => !item.external && indexable(item)).map(item => `/hub/${item.slug}/`),
  ];
  const entries = paths.map(path => {
    const loc = new URL(path, site).href.replaceAll('&', '&amp;');
    return `  <url><loc>${loc}</loc></url>`;
  });
  return new Response(`<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${entries.join('\n')}
</urlset>
`, {headers: {'Content-Type': 'application/xml; charset=utf-8'}});
}
