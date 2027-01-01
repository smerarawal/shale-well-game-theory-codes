exec(open('maps.py').read().split('plt.rcParams')[0])
import base64,json
data={}
for name,(fields,source) in rocks.items():
 data[name]=dict(source=source,shape=fields[0].shape,arrays=[base64.b64encode(v.astype('<f4').tobytes()).decode() for v in fields])
colors=['#%02x%02x%02x'%tuple(c) for c in plt.cm.viridis(np.linspace(0,1,256),bytes=True)[:,:3]]
page="""<!doctype html><meta charset="utf-8"><title>Reservoir sections</title>
<style>body{font:16px system-ui;max-width:1200px;margin:3vh auto;padding:0 2vw}select,button{padding:7px;font:inherit}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:20px}canvas{width:100%;image-rendering:pixelated;cursor:crosshair}input{width:100%}#bar{height:15px}#ticks{display:flex;justify-content:space-between}section{padding:10px;background:#f5f6f8}small{display:block;margin:15px 0}</style>
<h1>Reservoir sections</h1><select id="rock"></select> <select id="direction"><option>Kx</option><option>Ky</option><option>Kz</option><option>Porosity</option></select> <label><input type="checkbox" id="local" style="width:auto"> Stretch colours to this volume</label>
<p id="desc"></p><main></main><p id="value"></p><div id="bar"></div><div id="ticks"></div>
<small>Click any cell to locate it in the other sections. Plans have increasing y upward. Depth increases downward. Distances are local feet from the model origin. Sections fill the panel, so vertical scale is exaggerated. No smoothing. Dotted crosshairs mark the selected cell.</small>
<small>Permeability uses logarithmic colour in mD. Porosity is a fraction. The default range is shared across rocks. SPE10 benchmark cuts use the solver’s 10⁻⁶ mD and 0.01 porosity floors. Synthetic inputs are exploratory. These maps have no geographic coordinates.</small>
<script>
const data=DATA,colors=COLORS,$=s=>document.querySelector(s),r=$('#rock'),f=$('#direction');
for(let k in data)r.add(new Option(k.replace('_',' '),k))
let axes=[[0,1,2],[0,2,1],[1,2,0]],pos,dims,L,a;
const labels=['x','y','depth'];
axes.forEach(([i,j,k],n)=>{
let el=document.createElement('section');el.innerHTML='<b>'+['Plan • x–y','Section • x–depth','Section • y–depth'][n]+'</b><p></p><canvas width=480 height=400></canvas><input type=range min=0 step=1>';document.querySelector('main').append(el);
el.querySelector('input').oninput=e=>{pos[k]=+e.target.value;draw()};
el.querySelector('canvas').onclick=e=>{let b=e.target.getBoundingClientRect();pos[i]=Math.min(dims[i]-1,Math.floor(dims[i]*(e.clientX-b.left)/b.width));let t=Math.min(dims[j]-1,Math.floor(dims[j]*(e.clientY-b.top)/b.height));pos[j]=j==1?dims[j]-1-t:t;draw()}
})
function init(){
let o=data[r.value];dims=[...o.shape].reverse();L=dims[0]==16?[320,320,24]:[480,240,48];pos=dims.map(v=>Math.floor(v/2));
$('#desc').textContent=o.source+'   |   '+dims.join(' × ')+' cells   |   '+L.join(' × ')+' ft';a=o.arrays.map(b=>new Float32Array(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer));draw()}
function draw(){
let m=f.selectedIndex,v=a[m],log=m<3,trans=x=>log?Math.log10(x):x,lo=log?-6:0,hi=log?5:1;
if($('#local').checked){lo=trans(Math.min(...v));hi=trans(Math.max(...v))}
let idx=p=>p[0]+dims[0]*(p[1]+dims[1]*p[2]);
let coord=k=>labels[k]+' '+((pos[k]+.5)*L[k]/dims[k]).toFixed(1)+' ft';
axes.forEach(([i,j,k],n)=>{
let el=document.querySelectorAll('section')[n],s=el.querySelector('input'),c=el.querySelector('canvas'),ctx=c.getContext('2d');s.max=dims[k]-1;s.value=pos[k];el.querySelector('p').textContent=coord(k)+' • slice '+(pos[k]+1)+' / '+dims[k];
let w=c.width/dims[i],h=c.height/dims[j],y=t=>j==1?dims[j]-1-t:t;
for(let x=0;x<dims[i];x++)for(let t=0;t<dims[j];t++){let p=[...pos];p[i]=x;p[j]=t;let z=trans(v[idx(p)]);ctx.fillStyle=colors[hi==lo?128:Math.max(0,Math.min(255,Math.round(255*(z-lo)/(hi-lo))))];ctx.fillRect(x*w,y(t)*h,Math.ceil(w),Math.ceil(h))}
ctx.strokeStyle='white';ctx.setLineDash([4,4]);ctx.beginPath();let x=w*(pos[i]+.5),b=h*(y(pos[j])+.5);ctx.moveTo(x,0);ctx.lineTo(x,400);ctx.moveTo(0,b);ctx.lineTo(480,b);ctx.stroke()})
$('#value').textContent=[0,1,2].map(coord).join(' • ')+'   |   '+a.map((v,i)=>f.options[i].text+' '+v[idx(pos)].toPrecision(4)+(i<3?' mD':'')).join(' • ');
$('#bar').style.background=lo==hi?colors[128]:'linear-gradient(to right,'+colors.join(',')+')';
$('#ticks').innerHTML=Array.from({length:lo==hi?1:6},(_,i)=>{let z=lo+(hi-lo)*i/5;return '<span>'+(log?10**z:z).toPrecision(3)+'</span>'}).join('')}
r.onchange=init;f.onchange=draw;$('#local').onchange=draw;init()
</script>"""
Path('Reservoir.html').write_text(page.replace('DATA',json.dumps(data)).replace('COLORS',json.dumps(colors)))
