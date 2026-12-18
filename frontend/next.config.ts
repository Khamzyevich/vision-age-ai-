import type { NextConfig } from 'next';
const target=process.env.VISION_API_INTERNAL || 'http://127.0.0.1:8000';
const config: NextConfig={
  poweredByHeader:false,
  distDir:process.env.NODE_ENV==='development'?'.next-dev':'.next',
  experimental:{cpus:1},
  async rewrites(){return [{source:'/api/:route*',destination:`${target}/api/:route*`}];},
  async headers(){return [{source:'/:path*',headers:[{key:'Permissions-Policy',value:'camera=(self), microphone=(), geolocation=()'},{key:'X-Frame-Options',value:'DENY'},{key:'X-Content-Type-Options',value:'nosniff'},{key:'Referrer-Policy',value:'no-referrer'}]}];},
};
export default config;
