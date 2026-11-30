import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'TermDiff — Learning from the few',
  description: 'Class-conditional diffusion for bank marketing data. A reproducible study of TabDDPM, CTGAN and minority-class augmentation.',
  robots: { index: true, follow: true },
};
export default function RootLayout({ children }: Readonly<{children: React.ReactNode}>) {
  return <html lang="en" suppressHydrationWarning><head><script dangerouslySetInnerHTML={{ __html: `try{var t=localStorage.getItem('termdiff-theme');document.documentElement.dataset.theme=t==='light'||t==='dark'?t:matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}catch(e){document.documentElement.dataset.theme='dark'}` }}/></head><body>{children}</body></html>;
}
