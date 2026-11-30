# Application

This directory contains the Next.js application for exploring experimental results.

From this directory, use Node.js 22 and run:

```powershell
npm ci
npm run dev
```

Run `npm run typecheck` and `npm run build` to check the application and produce the static export in `out`. The application reads experiment data from `public/data`. The Python models and training commands are documented in the root README.
