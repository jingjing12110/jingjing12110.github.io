import { execFileSync } from 'node:child_process';
import { statSync } from 'node:fs';

// Use content history, not checkout times, for clean builds on GitHub Pages.
const paths = ['src/content/*.md', 'src/content/*.yaml', ':(exclude)src/content/**/README.md'];
function git(...args) {
  return execFileSync('git', [...args, '--', ...paths], {encoding:'utf8', stdio:['ignore','pipe','ignore']});
}

export function contentDate() {
  let latest = 0;
  try {
    latest = Number(git('log','-1','--format=%ct')) * 1000;
    const local = git('ls-files','--modified','--others','--exclude-standard','-z')
      + git('diff','--cached','--name-only','-z');
    for (const file of local.split('\0').filter(Boolean)) {
      latest = Math.max(latest, statSync(file,{throwIfNoEntry:false})?.mtimeMs ?? 0);
    }
  } catch {
    // A source archive may not include Git history.
  }
  if (!latest) {
    const files = import.meta.glob(['../content/**/*.{md,yaml}', '!**/README.md'], {query:'?raw'});
    for (const file of Object.keys(files)) {
      latest = Math.max(latest, statSync('src/lib/'+file).mtimeMs);
    }
  }
  return new Date(latest);
}
