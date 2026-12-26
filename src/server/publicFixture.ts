import { SynapseDataset } from '../core/types';

/** Public-only demo data boundary. This is not a production authorization layer. */
export function publicFixtureDataset(source: SynapseDataset): SynapseDataset {
  const users = source.users.filter(u => !u.is_private).map(({ private_metadata, ...u }) => u);
  const userIds = new Set(users.map(u => u.id));
  const posts = source.posts.filter(p => p.is_approved && userIds.has(p.author_id));
  const postIds = new Set(posts.map(p => p.id));
  return {
    users,
    posts,
    activities: source.activities.filter(a => a.is_active),
    edges: source.edges.filter(e => userIds.has(e.source_user_id) && userIds.has(e.target_user_id)),
    events: source.events.filter(e => userIds.has(e.user_id) && (e.entity_type !== 'post' || postIds.has(e.entity_id))),
  };
}
