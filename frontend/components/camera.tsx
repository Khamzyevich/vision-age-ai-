'use client';
import { Camera, Circle, ScanLine, ShieldCheck, Play, Pause, Square, ImageDown, Video, Radio, SlidersHorizontal, UserRound, X } from 'lucide-react';
import { useState, useEffect, useRef } from 'react';
import { AppSettings, Frame, Person, clock, pct, download } from './types';
import { Empty, Notice, Switch } from './ui';

type Phase='idle'|'opening'|'connecting'|'live'|'paused';
const baseLayers={people:true,faces:true,labels:true,conf:true,ids:true,landmarks:false};
type Layers=typeof baseLayers;
const layerLabels={people:'Person boxes',faces:'Face boxes',labels:'Labels',conf:'Confidence',ids:'Tracking IDs',landmarks:'Landmarks'};
function overlay(canvas:HTMLCanvasElement,src:HTMLCanvasElement,r:Frame,layer:Layers){
  canvas.width=r.width;canvas.height=r.height;const c=canvas.getContext('2d');if(!c)return;c.drawImage(src,0,0);
  const scale=Math.max(.7,r.width/880);c.lineWidth=2.3*scale;c.font=`700 ${Math.round(13*scale)}px ui-monospace, monospace`;
  function box(b:number[],color:string,label:string,preferBelow=false){const [x,y,X,Y]=b;c!.strokeStyle=color;c!.strokeRect(x,y,X-x,Y-y);if(!layer.labels||!label)return;
    const w=c!.measureText(label).width+14*scale,h=21*scale;const lx=Math.max(0,Math.min(x,r.width-w));
    const ly=Math.min(r.height-h,Math.max(0,preferBelow?Y:y-h));c!.fillStyle=color;c!.fillRect(lx,ly,w,h);c!.fillStyle='#08111e';c!.fillText(label,lx+7*scale,ly+14*scale);}
  for(const p of r.people){
    if(layer.people)box(p.box,'#65aeff',`PERSON${layer.ids?' #'+p.id:''}${layer.conf?' · '+pct(p.yolo_confidence):''}`);
    if(layer.faces&&p.face)box(p.face.box,'#ac8bff',p.age_range?`AGE ≈ ${p.age_range}${layer.conf?' · '+pct(p.age_confidence):''}`:'AGE UNAVAILABLE',true);
    if(layer.landmarks&&p.face){c.fillStyle='#ffddb0';for(const [x,y] of p.face.landmarks){c.beginPath();c.arc(x,y,2.7*scale,0,2*Math.PI);c.fill();}}
  }
}

export function CameraStudio({settings,onFrame,onClear,last,goSettings,publicMode=false}:{settings:AppSettings;onFrame:(f:Frame)=>void;onClear:()=>void;last:Frame|null;goSettings:()=>void;publicMode?:boolean}){
  const [phase,setPhase]=useState<Phase>('idle');const phaseRef=useRef<Phase>('idle'); const [problem,setProblem]=useState('');const [warning,setWarning]=useState('');
  const [devices,setDevices]=useState<MediaDeviceInfo[]>([]);const [selectedCamera,setDevice]=useState('');const [selectedPerson,setPerson]=useState<number|null>(null);
  const [layers,setLayers]=useState(baseLayers);const layersRef=useRef(baseLayers);const [showLayers,setShowLayers]=useState(false);
  const [hasOutput,setOutput]=useState(false);const [consent,setConsent]=useState(false);const [recording,setRecording]=useState(false);const [confirmRecord,setConfirmRecord]=useState(false);
  const vid=useRef<HTMLVideoElement>(null),output=useRef<HTMLCanvasElement>(null),socket=useRef<WebSocket|null>(null),media=useRef<MediaStream|null>(null);
  const recorder=useRef<MediaRecorder|null>(null), recordTimer=useRef<number>(0), timer=useRef<number>(0), deadline=useRef<number>(0), token=useRef(0);
  const displayed=useRef<{canvas:HTMLCanvasElement;frame:Frame}|null>(null);const activePerson=last?.people.find(p=>p.id===selectedPerson);
  function move(p:Phase){phaseRef.current=p;setPhase(p);}
  function stopRecording(){window.clearTimeout(recordTimer.current);if(recorder.current?.state==='recording')recorder.current.stop();}
  function stop(update=true){
    token.current++;window.clearTimeout(timer.current);window.clearTimeout(deadline.current);
    const w=socket.current;socket.current=null;if(w){w.onmessage=null;w.onclose=null;w.onerror=null;w.close();}
    media.current?.getTracks().forEach(x=>x.stop());media.current=null;stopRecording();
    if(vid.current){vid.current.srcObject=null;vid.current.pause();}
    displayed.current=null;const c=output.current;c?.getContext('2d')?.clearRect(0,0,c.width,c.height);
    if(update){onClear();move('idle');setOutput(false);setPerson(null);setConfirmRecord(false);}
  }
  async function listCameras(){if(!navigator.mediaDevices)return;try{setDevices((await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput'));}catch{/* permission may not yet be granted */}}
  useEffect(()=>{void listCameras();const md=navigator.mediaDevices;md?.addEventListener('devicechange',listCameras);return()=>{md?.removeEventListener('devicechange',listCameras);if(recorder.current)recorder.current.onstop=null;stop(false);};},[]);
  useEffect(()=>{layersRef.current=layers;const old=displayed.current;if(old&&output.current)overlay(output.current,old.canvas,old.frame,layers);},[layers]);
  async function start(device=selectedCamera){
    stop();setProblem('');setWarning('');move('opening');const id=token.current;
    if(!navigator.mediaDevices?.getUserMedia){setProblem('Camera access requires HTTPS or localhost and a supported browser.');move('idle');return;}
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{...(device?{deviceId:{exact:device}}:{facingMode:{ideal:'user'}}),width:{ideal:1280},height:{ideal:720}},audio:false});
      if(token.current!==id||!vid.current){stream.getTracks().forEach(t=>t.stop());return;}
      media.current=stream;vid.current.srcObject=stream;await vid.current.play();if(token.current!==id)return;void listCameras();
      stream.getVideoTracks()[0].addEventListener('ended',()=>{if(token.current===id){stop();setProblem('The camera was disconnected. Select a camera and restart.');}});
      move('connecting');const scheme=location.protocol==='https:'?'wss:':'ws:';
      const w=new WebSocket(`${scheme}//${location.host}/api/live`);socket.current=w;let pending:HTMLCanvasElement|null=null;let sent=0;
      const fail=(m:string)=>{if(token.current===id){stop();setProblem(m);}};
      const watchdog=()=>{window.clearTimeout(deadline.current);deadline.current=window.setTimeout(()=>fail('The model server did not respond. Check the models and try again.'),45000);};watchdog();
      function queue(){if(token.current!==id||phaseRef.current!=='live'||w.readyState!==WebSocket.OPEN)return;
        timer.current=window.setTimeout(capture,Math.max(0,1000/settings.fps-(performance.now()-sent)));}
      function capture(){
        if(token.current!==id||w.readyState!==WebSocket.OPEN||pending||phaseRef.current!=='live')return;
        const v=vid.current;if(!v||!v.videoWidth||v.readyState<2){timer.current=window.setTimeout(capture,60);return;}
        const c=document.createElement('canvas'), s=Math.min(1,settings.imgsz/v.videoWidth,settings.imgsz/v.videoHeight);
        c.width=Math.floor(v.videoWidth*s);c.height=Math.floor(v.videoHeight*s);const ctx=c.getContext('2d');if(!ctx){fail('Cannot open a camera canvas.');return;}
        ctx.drawImage(v,0,0,c.width,c.height);pending=c;
        c.toBlob(b=>{if(token.current!==id)return;if(!b||phaseRef.current!=='live'||w.readyState!==WebSocket.OPEN){pending=null;return;}
          sent=performance.now();w.send(b);watchdog();},'image/jpeg',.78);
      }
      w.onopen=()=>w.send(JSON.stringify(settings));
      w.onmessage=({data})=>{
        if(token.current!==id)return;
        try{
          const m=JSON.parse(data);if(m.type==='error'){fail(m.detail);return;}
          if(m.type==='ready'){window.clearTimeout(deadline.current);move('live');setWarning(m.warning||'');queue();return;}
          if(m.type==='pong'){queue();return;}
          if(m.type==='result'||m.type==='skipped'){
            window.clearTimeout(deadline.current);
            if(m.type==='result'&&pending&&phaseRef.current==='live'&&output.current){overlay(output.current,pending,m,layersRef.current);displayed.current={canvas:pending,frame:m};setOutput(true);onFrame(m);}
            pending=null;queue();
          }
        }catch{fail('The model server returned an invalid response.');}
      };
      w.onerror=()=>fail('The inference connection failed. Check the camera server and try again.');
      w.onclose=()=>fail('The inference connection closed. Start a new camera session.');
    }catch(error){if(token.current!==id)return;stop();setProblem(error instanceof DOMException?`${error.name}: ${error.message}`:'Could not open the selected camera.');}
  }
  function flipPause(){
    if(phaseRef.current==='live'){onClear();move('paused');window.clearTimeout(timer.current);socket.current?.send('pause');setPerson(null);}
    else if(phaseRef.current==='paused'){move('live');socket.current?.send('ping');}
  }
  async function analytics(format:'csv'|'pdf'){if(!last)return;try{const r=await fetch(`/api/session-report/${format}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(last.summary)});if(!r.ok)throw new Error(`Report unavailable (${r.status})`);download(await r.blob(),`vision-session.${format}`);}catch(e){setProblem((e as Error).message);}}
  function screenshot(){if(output.current&&hasOutput)output.current.toBlob(b=>{if(b)download(b,'vision-annotated-frame.png');});}
  function videoRecord(){
    if(recording){stopRecording();return;}const canvas=output.current;
    if(!canvas?.captureStream||typeof MediaRecorder==='undefined'){setProblem('This browser does not support annotated video recording. Use Download frame or a compatible desktop browser.');return;}
    if(!confirmRecord){setConfirmRecord(true);return;}setConfirmRecord(false);
    try{const stream=canvas.captureStream(Math.min(settings.fps,12));
      const mime=['video/webm;codecs=vp8','video/webm','video/mp4'].find(x=>MediaRecorder.isTypeSupported(x));
      const r=new MediaRecorder(stream,mime?{mimeType:mime,videoBitsPerSecond:1800000}:undefined);const parts:Blob[]=[];recorder.current=r;
      r.ondataavailable=({data})=>{if(data.size)parts.push(data);};r.onstop=()=>{setRecording(false);recorder.current=null;stream.getTracks().forEach(t=>t.stop());if(parts.length)download(new Blob(parts,{type:r.mimeType}),`vision-annotated.${r.mimeType.includes('mp4')?'mp4':'webm'}`);};
      r.onerror=()=>{setProblem('Could not record this stream.');stopRecording();};r.start(750);setRecording(true);recordTimer.current=window.setTimeout(stopRecording,60000);
    }catch{setProblem('Could not start video recording in this browser.');}
  }
  const live=phase==='live', streaming=live||phase==='paused', active=phase!=='idle';
  return <>
    <div className="live-grid">
      <section className="panel camera-panel">
        <header className="panel-head"><div className="panel-title"><span className="sq blue"><Video size={17}/></span><div><h2>Camera feed</h2><p>ON-DEVICE CAPTURE · LOCAL INFERENCE SERVER</p></div></div><span className={`pill ${live?'green':''}`}><Circle size={7} fill="currentColor"/>{phase==='live'?'Streaming':phase}</span></header>
        <div className={`camera-stage ${active?'active':''}`}>
          <video ref={vid} playsInline muted autoPlay className={!active||hasOutput?'video hidden-preview':'video'} aria-label="Raw camera preview"/>
          <canvas ref={output} className={!hasOutput||!active?'video hidden-preview':'video'} aria-label="Annotated camera video"/>
          {!active&&<div className="viewfinder"><span className="vf tl"/><span className="vf tr"/><span className="vf bl"/><span className="vf br"/><div><div className="camera-glow"><ScanLine size={37} strokeWidth={1.4}/></div><h3>Camera is off</h3><p>Start the camera to detect people and estimate age ranges from visible faces.</p></div></div>}
          {active&&<div className="feed-hud"><span><Radio size={13}/>{phase==='paused'?'PAUSED':phase==='live'?'FEED 01':'CONNECTING'}</span><span>{live&&last?`${last.fps?.toFixed(1)??'—'} FPS · ${Math.round(last.latency_ms)} MS`:null}</span></div>}
        </div>
        <div className="camera-controls"><div className="inline">
          {!active?<button className="primary" disabled={!consent} onClick={()=>void start()}><Play size={16}/> Start camera</button>:<button className="button danger" onClick={()=>stop()}><Square size={15}/> Stop camera</button>}
          {streaming&&<button className="button" onClick={flipPause}>{live?<Pause size={15}/>:<Play size={15}/>} {live?'Pause':'Resume'}</button>}
          <label className="camera-select"><Camera size={16}/><select aria-label="Choose camera" value={selectedCamera} onChange={e=>{setDevice(e.target.value);if(active)void start(e.target.value);}}><option value="">Default camera</option>{devices.map((d,i)=>d.deviceId&&<option key={d.deviceId} value={d.deviceId}>{d.label||`Camera ${i+1}`}</option>)}</select></label>
        </div><button className="button" onClick={()=>setShowLayers(v=>!v)} aria-expanded={showLayers}><SlidersHorizontal size={15}/> Overlays</button></div>
        {showLayers&&<div className="toggle-row">{(Object.keys(layers) as (keyof Layers)[]).map(k=><Switch key={k} checked={layers[k]} onChange={b=>setLayers(l=>({...l,[k]:b}))} label={layerLabels[k]}/>)}</div>}
        {hasOutput&&active&&<div className="camera-controls export-row"><button className="button" onClick={screenshot}><ImageDown size={16}/> Download frame</button><button className="button" disabled={!recording&&!live} onClick={videoRecord}><Video size={16}/> {recording?'Stop and download video':'Record annotated video'}</button></div>}
        {!publicMode&&last&&<div className="camera-controls export-row"><button className="button" onClick={()=>void analytics('csv')}><ImageDown size={14}/> Session CSV</button><button className="button" onClick={()=>void analytics('pdf')}><ImageDown size={14}/> Session PDF</button></div>}
        {confirmRecord&&<div className="camera-note"><Notice>The next 60 seconds at most will be recorded in this browser, with no audio, and downloaded locally. Record only with permission from those shown. <button className="button" onClick={videoRecord}>Confirm recording</button><button className="button" onClick={()=>setConfirmRecord(false)}>Cancel</button></Notice></div>}
        <div className="camera-note"><Switch checked={consent} onChange={b=>{setConsent(b);if(!b)stop();}} label="I have permission from the people in view"/>
        <p><ShieldCheck size={14}/> Frames are sent to the configured server for inference and are not saved. {!publicMode&&<button className="link" onClick={goSettings}>{settings.persist?'Aggregate session history is on.':'Session history is off.'}</button>}</p>
        {warning&&<Notice>{warning}</Notice>}{problem&&<Notice kind="error">{problem}</Notice>}</div>
      </section>
      <section className="panel person-panel"><header className="panel-head"><div className="panel-title"><span className="sq violet"><UserRound size={17}/></span><div><h2>Human analysis</h2><p>LIVE TRACKS · SESSION ONLY</p></div></div><span className="pill">{live&&last?last.people.length:0}</span></header>
      {live&&last?.people.length?<div className="person-list">{last.people.map(p=><button key={p.id} onClick={()=>setPerson(p.id)} className={`person-button ${selectedPerson===p.id?'selected':''}`}><div><strong>Person #{p.id}</strong><span>YOLO {pct(p.yolo_confidence)}</span></div><div><strong className="purple">{p.age_range?`≈ ${p.age_range}`:'Age unavailable'}</strong><span>{p.age_range?`Age ${pct(p.age_confidence)}`:p.face_status}</span></div></button>)}</div>:<Empty title={phase==='paused'?'Analysis paused':'No active tracks'}>People and face status appear here from the live camera.</Empty>}
      {live&&activePerson&&<PersonDetail person={activePerson} onClose={()=>setPerson(null)}/>}
      </section>
    </div>
    <section className="panel timeline-card"><header className="panel-head"><div className="panel-title"><span className="sq blue"><Radio size={17}/></span><div><h2>Detection timeline</h2><p>RECENT SESSION TRACK EVENTS</p></div></div></header>
    {last?.timeline.length?<ul className="timeline">{[...last.timeline].reverse().slice(0,12).map((e,i)=><li key={`${e.at}-${e.id}-${i}`}><span className={`dot ${e.type==='inactive'?'muted':''}`}/><strong>Track #{e.id}</strong><span>{e.type==='entered'?'Entered':'Inactive'}</span><time>{clock(e.at)}</time></li>)}</ul>:<Empty title="No detection events yet">New and inactive tracks appear here when the camera is running.</Empty>}
    </section>
  </>;
}
function PersonDetail({person:p,onClose}:{person:Person;onClose:()=>void}){
  return <div className="person-detail"><div className="between"><strong>Track #{p.id} details</strong><button className="icon-button" aria-label="Close detail" onClick={onClose}><X size={16}/></button></div>
  <dl><dt>Face</dt><dd>{p.face?'Detected':'Unavailable'}</dd><dt>Face confidence</dt><dd>{pct(p.face?.confidence)}</dd><dt>Face quality</dt><dd>{p.face_status}</dd><dt>Age status</dt><dd>{p.age_status}</dd><dt>First seen</dt><dd>{clock(p.first_seen)}</dd><dt>Last seen</dt><dd>{clock(p.last_seen)}</dd></dl>
  {p.probabilities&&<div className="probabilities">{Object.entries(p.probabilities).map(([v,n])=><div key={v}><span>{v}</span><progress max={1} value={n}/><span>{pct(n)}</span></div>)}</div>}</div>;
}
