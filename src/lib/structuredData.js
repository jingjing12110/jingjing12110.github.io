import {profile, research} from './data';

const university = {'@type':'CollegeOrUniversity', name:profile.affiliation};

export function profilePage(site) {
  return {
    '@type':'ProfilePage', url:site.href,
    mainEntity:{
      '@type':'Person', '@id':new URL('/#person', site).href,
      name:profile.name, alternateName:profile.nameZh, jobTitle:profile.position,
      url:site.href, image:new URL(profile.photo, site).href, worksFor:university,
      knowsAbout:research.map(topic => topic.name),
      sameAs:[profile.links['Google Scholar'],profile.links.GitHub].filter(Boolean)
    }
  };
}

export function researchGroup(site) {
  return {
    '@type':'ResearchOrganization', '@id':new URL('/group/#organization', site).href,
    name:profile.group, url:new URL('/group/', site).href,
    logo:new URL('/images/branding/logo.svg', site).href,
    parentOrganization:university,
    member:{'@type':'Person','@id':new URL('/#person', site).href,name:profile.name}
  };
}
