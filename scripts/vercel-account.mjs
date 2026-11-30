// Reuse the official CLI's authenticated session; never print its credential.
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
const file = join(process.env.APPDATA, 'com.vercel.cli', 'Data', 'auth.json');
const auth = JSON.parse(await readFile(file, 'utf8'));
const response = await fetch('https://api.vercel.com/v2/teams', {
  headers: { Authorization: `Bearer ${auth.token}` },
});
if (!response.ok) throw new Error(`Vercel account lookup: ${response.status}`);
const result = await response.json();
console.log(JSON.stringify(result.teams.map(({ id, slug, name, billing }) => ({
  id, slug, name, plan: billing?.plan,
})), null, 2));
