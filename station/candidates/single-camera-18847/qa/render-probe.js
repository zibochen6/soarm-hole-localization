// Test-only wrapper around the same canvas function used by both shipped pages.
const drawStationMarks=paint;
let drawnMarks=new Map(), paintedStream='', paintedSeq='', markedSide='';
paint=function(colors, focusedId) {
  const marks=new Map();
  drawStationMarks(id=>{
    const color=typeof colors==='function' ? colors(id) : undefined;
    if (color==='#98e9ab' || color==='#ff9c8c') marks.set(id,color==='#98e9ab'?'installed':'missing');
    return color;
  },focusedId);
  drawnMarks=marks; paintedStream=picture?.stream; paintedSeq=picture?.seq; markedSide=meta?.side;
};
window.soarmBench={marks:[],guides:[],camera:null};
const seenMarks=new Map();
let lastGuide='';
function samplePaint() {
  const t=performance.now(), c=document.querySelector('#cam'), guide=document.querySelector('#station');
  if (c?.dataset.seq && !document.hidden && !window.soarmBench.camera) window.soarmBench.camera={t,seq:c.dataset.seq};
  if (!document.hidden && paintedStream && paintedSeq && c?.dataset.seq===String(paintedSeq)) {
    for (const [hole,state] of drawnMarks) {
      if (seenMarks.get(hole)===state) continue;
      seenMarks.set(hole,state);
      window.soarmBench.marks.push({t,stream:paintedStream,seq:String(paintedSeq),side:markedSide,hole,state});
    }
  }
  if (guide) {
    const entry=[guide.dataset.state,document.querySelector('#guide')?.textContent,
      document.querySelector('#left-value')?.textContent,document.querySelector('#right-value')?.textContent];
    const key=JSON.stringify(entry);
    if(key!==lastGuide){lastGuide=key;window.soarmBench.guides.push({t,entry});}
  }
  requestAnimationFrame(samplePaint);
}
requestAnimationFrame(samplePaint);
