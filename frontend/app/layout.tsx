import type { Metadata } from 'next';
import './globals.css';
export const metadata:Metadata={title:'Vision Age AI | Computer Vision Studio',description:'Private-by-default real-time person detection and approximate age-range estimation.'};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en"><body>{children}</body></html>;}
