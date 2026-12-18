'use client';
import { Eye, Radar } from 'lucide-react';
import type {ReactNode} from 'react';
export function Logo(){return <div className="brand"><div className="brand-icon"><Eye size={23}/></div><div>VISION AGE <em>AI</em><small>COMPUTER VISION STUDIO</small></div></div>}
export function Empty({title,children}:{title:string;children?:ReactNode}){return <div className="empty"><span className="empty-icon"><Radar size={22}/></span><strong>{title}</strong>{children&&<p>{children}</p>}</div>}
export function Section({tag,title,description,action}:{tag:string;title:string;description:string;action?:ReactNode}){return <div className="section-head"><div><div className="eyebrow">{tag}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>}
export function Notice({children,kind='info'}:{children:ReactNode;kind?:'info'|'error'|'ok'}){return <div className={`notice ${kind}`} role={kind==='error'?'alert':undefined}>{children}</div>}
export function Switch({checked,onChange,label,disabled}:{checked:boolean;onChange:(b:boolean)=>void;label:string;disabled?:boolean}){return <label className="switch"><input type="checkbox" checked={checked} disabled={disabled} onChange={e=>onChange(e.target.checked)}/><span className="knob"/><span>{label}</span></label>}
