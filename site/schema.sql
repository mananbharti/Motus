-- The waitlist, a D1 (SQLite) database.
--   npx wrangler d1 execute motus-waitlist --remote --file=schema.sql
create table if not exists people (
  id integer primary key,
  email text not null unique collate nocase,
  key text not null unique,  -- known only to the browsers that signed up with this address
  joined text not null default (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  agreed text not null,      -- the sentence they saw next to the button
  came text,                 -- ?from=... in the link they followed
  use text                   -- what they would point it at, if they said
);
