// Drafts and examples are preview-only. Unlisted pages still have a public URL.
export function inBuild(item) {
  return import.meta.env.DEV || !(item.draft || item.example);
}

export function indexable(item) {
  return item.listed !== false && !item.draft && !item.example;
}
