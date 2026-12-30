import {parse} from 'yaml';
const files = import.meta.glob('../content/*.yaml', {query:'?raw', import:'default', eager:true});
function read(key) {
  return parse(files['../content/'+key+'.yaml']);
}
export const profile = read('profile');
function groups(key) {
  const {visible, ...sections} = read(key) ?? {};
  if (visible === false) return [];
  return Object.entries(sections)
    .map(([heading, rows]) => ({heading, items: (rows ?? []).filter(row => row?.name?.trim() || (key === 'members' && row?.profile))}))
    .filter(group => group.items.length);
}
export const members = groups('members');
const projectData = read('research-projects');
export const projects = (projectData?.visible === false ? [] : projectData?.projects ?? [])
  .filter(project => project?.title?.trim())
  .sort((a,b) => (parseInt(b.period) || 0) - (parseInt(a.period) || 0));
export const collaborators = groups('collaborators');
const surname = person => person.surname || person.name.trim().split(/\s+/).pop();
for (const group of collaborators) {
  if (group.heading === 'Academic Collaborators') {
    group.items.sort((a,b) => surname(a).localeCompare(surname(b), 'en'));
  }
}
export const research = read('research');
export const news = read('news');
export const papers = read('publications').sort((a,b)=>b.year-a.year);
if (new Set(papers.map(p=>p.id)).size !== papers.length) throw Error('Duplicate publication ID');
