export const bins=['0–9','10–19','20–29','30–39','40–49','50–59','60–69','70+'];
export interface Aggregate{unique_tracks:number;visible:number;observations:number;faces:number;age_success:number;age_unavailable:number;average_yolo:number;average_age:number;average_latency_ms:number;distribution:Record<string,number>}
export interface Person{id:number;box:number[];yolo_confidence:number;face:{box:number[];landmarks:number[][];confidence:number}|null;face_status:string;age_range:string|null;age_confidence:number|null;age_status:string;probabilities:Record<string,number>|null;first_seen:string;last_seen:string}
export interface Event{at:string;type:string;id:number}
export interface Frame{type:'result';width:number;height:number;at:string;visible_faces?:number;device:string;warning:string|null;age_provider:string;fps:number|null;latency_ms:number;people:Person[];timeline:Event[];summary:Aggregate}
export interface AppSettings{conf:number;iou:number;imgsz:number;max_det:number;fps:number;device:'cpu'|'cuda'|'default';age_conf:number;persist:boolean;yolo_id:number|null;age_id:number|null}
export const defaults:AppSettings={conf:.35,iou:.55,imgsz:640,max_det:25,fps:8,device:'default',age_conf:.55,persist:false,yolo_id:null,age_id:null};
export interface Model{id:number;name:string;version:string;model_type:'age'|'yolo';metrics:Record<string,unknown>;source:string;filename:string;ready:boolean}
export interface Dataset{id:number;name:string;dataset_type:'age'|'yolo';image_count:number;license:string;status:string;source:string;details:{counts:Record<string,number>;samples:string[];classes:string[];class_counts:Record<string,number>;annotations:number;split_protocol:string;download_status:string}}
export interface Spec{kind:'age'|'yolo';action:'train'|'evaluate'|'export';batch:number;device:'cpu'|'cuda';epochs:number;imgsz:number;optimizer:'AdamW'|'SGD';augment:boolean;lr:number;model_id:number|null;dataset_id:number|null;resume_id:number|null}
export interface Job{id:number;model_id:number|null;dataset_id:number|null;configuration:Spec;status:string;progress:number;logs:string;metrics:Record<string,unknown>;checkpoint:boolean;onnx:boolean;created_at:string}
export interface Saved{id:number;started_at:string;ended_at:string|null;total_person_detections:number;total_face_detections:number;summary:Aggregate|Record<string,never>}
export interface State{device:{cuda:boolean;gpu:string|null;cpu_threads:number};models:{age:boolean;yolo:boolean;face:boolean};limits:{upload_mib:number;streams:number}}
export const pct=(v:number|null|undefined)=>v==null?'—':`${Math.round(v*100)}%`;
export const dt=(s:string)=>new Date(/[Zz]|[+-]\d\d:\d\d$/.test(s)?s:s+'Z').toLocaleString();
export const clock=(s:string)=>new Date(/[Zz]|[+-]\d\d:\d\d$/.test(s)?s:s+'Z').toLocaleTimeString();
export const isActive=(j:Job)=>['queued','running','cancelling'].includes(j.status);
export async function api<T>(url:string,options:RequestInit={}):Promise<T>{
  const res=await fetch(`/api${url}`,{cache:'no-store',...options});
  if(!res.ok){const obj=await res.json().catch(()=>({}));throw new Error(typeof obj.detail==='string'?obj.detail:Array.isArray(obj.detail)?obj.detail.map((e:{msg:string})=>e.msg).join('; '):`Request failed (${res.status})`);} return res.json() as Promise<T>;
}
export const json=(data:unknown)=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
export function download(blob:Blob,name:string){const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();window.setTimeout(()=>URL.revokeObjectURL(url),2000);}
