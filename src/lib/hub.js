import {inBuild} from './visibility';
import {parse} from 'yaml';
import seminars from '../content/hub/seminars.yaml?raw';
import talks from '../content/hub/talks.yaml?raw';

export const categories = {
  seminars: ['🎓','Seminars','Seminar'],
  talks: ['🎤','Talks','Talk'],
  blogs: ['✍️','Blogs','Blog'],
  'vibe-coding': ['💻','Vibe Coding','Vibe Coding']
};

function events(category, source) {
  return (parse(source) ?? []).map(({slug, speaker, type, ...item}) => ({
    ...item, category, author:speaker, event:type, external:true,
    slug:slug ? category+'/'+slug : undefined
  }));
}

const articles = import.meta.glob([
  '../content/hub/blogs/**/*.md',
  '../content/hub/vibe-coding/**/*.md',
  '!**/README.md'
], {eager:true});

export const posts = [
  ...events('seminars', seminars),
  ...events('talks', talks),
  ...Object.entries(articles).map(([path,{frontmatter,Content}])=>{
    const slug = path.split('/hub/')[1].slice(0,-3);
    return {...frontmatter, Content, slug, category:slug.split('/')[0]};
  })
].filter(inBuild)
  .sort((a,b)=>Date.parse(b.date)-Date.parse(a.date));

const month = new Intl.DateTimeFormat('en-US',{month:'short',timeZone:'UTC'});
const day = new Intl.DateTimeFormat('en-US',{month:'short',day:'2-digit',timeZone:'UTC'});
export function shortDate(date) {
  return (date.length===7 ? month : day).format(new Date(date));
}
