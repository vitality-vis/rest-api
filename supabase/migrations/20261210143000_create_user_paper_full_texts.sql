create table public.user_paper_full_texts (
  user_id uuid not null references auth.users (id) on delete cascade,
  paper_id text not null,
  full_text text not null,
  page_count integer not null default 0,
  char_count integer not null default 0,
  filename text,
  storage_path text,
  pdf_size_bytes integer,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (user_id, paper_id)
);

create trigger user_paper_full_texts_touch_updated_at
before update on public.user_paper_full_texts
for each row execute function public.touch_user_papers_updated_at();

-- Full-text rows are server managed. In particular, clients must not be able
-- to set storage_path, which the service role later uses to fetch private PDFs.
revoke all on public.user_paper_full_texts from anon, authenticated;
grant all on public.user_paper_full_texts to service_role;
alter table public.user_paper_full_texts enable row level security;
create policy user_paper_full_texts_manage_own
  on public.user_paper_full_texts for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

insert into storage.buckets (id, name, public)
values ('user-paper-pdfs', 'user-paper-pdfs', false)
on conflict (id) do update set public = false;
