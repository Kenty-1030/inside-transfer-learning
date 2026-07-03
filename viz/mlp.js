// viz/mlp.js — inside-transfer-learning 共通エンジン。
// 小さな全結合ネット（1→16→16→1, tanh）をブラウザ内で本当に学習させる。
// 依存なし。各ページから <script src="mlp.js"></script> で読み込む。
'use strict';

function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}

// ドメインA（事前学習用・データ豊富）とドメインB（転移先・データ希少）の真の関数
function fnA(x){return 0.50+0.32*Math.sin(2*Math.PI*x)+0.12*Math.sin(5*Math.PI*x+1.0)}
function fnB(x){return 0.42+0.30*Math.sin(2*Math.PI*x+1.1)+0.10*Math.sin(6*Math.PI*x)}

function sampleData(fn,n,noise,seed){
  const rng=mulberry32(seed),xs=[],ys=[];
  for(let i=0;i<n;i++){
    const x=rng();
    xs.push(x);ys.push(fn(x)+(rng()-0.5)*2*noise);
  }
  return{xs,ys};
}

class MLP{
  constructor(sizes,seed){
    this.sizes=sizes;this.L=sizes.length-1;
    const rng=mulberry32(seed||1);
    this.W=[];this.b=[];this.vW=[];this.vb=[];this.frozen=[];
    for(let l=1;l<sizes.length;l++){
      const nin=sizes[l-1],nout=sizes[l],w=new Float64Array(nin*nout),s=Math.sqrt(1/nin);
      for(let i=0;i<w.length;i++){
        const u=Math.max(1e-9,rng()),v=rng();
        w[i]=Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)*s;
      }
      this.W.push(w);this.b.push(new Float64Array(nout));
      this.vW.push(new Float64Array(w.length));this.vb.push(new Float64Array(nout));
      this.frozen.push(false);
    }
  }
  clone(){
    const m=new MLP(this.sizes,1);
    for(let l=0;l<this.L;l++){m.W[l]=this.W[l].slice();m.b[l]=this.b[l].slice()}
    return m;
  }
  forward(x){
    let a=[x];
    for(let l=0;l<this.L;l++){
      const nin=this.sizes[l],nout=this.sizes[l+1],out=new Array(nout);
      for(let o=0;o<nout;o++){
        let z=this.b[l][o];
        for(let i=0;i<nin;i++)z+=this.W[l][o*nin+i]*a[i];
        out[o]=l<this.L-1?Math.tanh(z):z;
      }
      a=out;
    }
    return a[0];
  }
  // 隠れ層lの全ユニットの活性（基底関数の可視化用）
  hidden(x,layer){
    let a=[x];
    for(let l=0;l<this.L;l++){
      const nin=this.sizes[l],nout=this.sizes[l+1],out=new Array(nout);
      for(let o=0;o<nout;o++){
        let z=this.b[l][o];
        for(let i=0;i<nin;i++)z+=this.W[l][o*nin+i]*a[i];
        out[o]=l<this.L-1?Math.tanh(z):z;
      }
      a=out;
      if(l===layer)return a;
    }
    return a;
  }
  // フルバッチ勾配降下（momentum付き）を1エポック。平均二乗誤差を返す
  trainEpoch(xs,ys,lr,mom){
    mom=mom==null?0.9:mom;
    const gW=this.W.map(w=>new Float64Array(w.length));
    const gb=this.b.map(b=>new Float64Array(b.length));
    let loss=0;const n=xs.length;
    for(let s=0;s<n;s++){
      const A=[[xs[s]]];
      for(let l=0;l<this.L;l++){
        const nin=this.sizes[l],nout=this.sizes[l+1],prev=A[l],cur=new Float64Array(nout);
        for(let o=0;o<nout;o++){
          let z=this.b[l][o];
          for(let i=0;i<nin;i++)z+=this.W[l][o*nin+i]*prev[i];
          cur[o]=l<this.L-1?Math.tanh(z):z;
        }
        A.push(cur);
      }
      const err=A[this.L][0]-ys[s];loss+=err*err;
      let delta=new Float64Array([2*err]);
      for(let l=this.L-1;l>=0;l--){
        const nin=this.sizes[l],nout=this.sizes[l+1],prev=A[l];
        for(let o=0;o<nout;o++){
          const d=delta[o];gb[l][o]+=d;
          for(let i=0;i<nin;i++)gW[l][o*nin+i]+=d*prev[i];
        }
        if(l>0){
          const nd=new Float64Array(nin);
          for(let i=0;i<nin;i++){
            let s2=0;
            for(let o=0;o<nout;o++)s2+=this.W[l][o*nin+i]*delta[o];
            nd[i]=s2*(1-prev[i]*prev[i]);
          }
          delta=nd;
        }
      }
    }
    for(let l=0;l<this.L;l++){
      if(this.frozen[l])continue;
      for(let i=0;i<this.W[l].length;i++){this.vW[l][i]=mom*this.vW[l][i]-lr*gW[l][i]/n;this.W[l][i]+=this.vW[l][i]}
      for(let i=0;i<this.b[l].length;i++){this.vb[l][i]=mom*this.vb[l][i]-lr*gb[l][i]/n;this.b[l][i]+=this.vb[l][i]}
    }
    return loss/n;
  }
  mse(xs,ys){
    let s=0;
    for(let i=0;i<xs.length;i++){const e=this.forward(xs[i])-ys[i];s+=e*e}
    return s/xs.length;
  }
  // 真の関数に対する汎化誤差（[0,1]を100分割して評価）
  genErr(fn){
    let s=0;
    for(let i=0;i<100;i++){const x=(i+0.5)/100,e=this.forward(x)-fn(x);s+=e*e}
    return s/100;
  }
  // 各層の重み変化量 ‖ΔW‖ / ‖W0‖（refは学習開始時のclone）
  layerDelta(ref){
    const out=[];
    for(let l=0;l<this.L;l++){
      let d=0,n0=1e-12;
      for(let i=0;i<this.W[l].length;i++){const dd=this.W[l][i]-ref.W[l][i];d+=dd*dd;n0+=ref.W[l][i]*ref.W[l][i]}
      out.push(Math.sqrt(d/n0));
    }
    return out;
  }
}

// ---- 描画ヘルパー ----
const PLOT_COLORS={paper:'#F1EFE8',grid:'rgba(136,135,128,0.25)',true:'#888780',
  pos:'#D85A30',neg:'#378ADD',teal:'#1D9E75',ink:'#2C2C2A'};

class Plot{
  constructor(cv,ymin,ymax){
    this.cv=cv;this.ctx=cv.getContext('2d');
    this.W=cv.width;this.H=cv.height;
    this.ymin=ymin==null?-0.15:ymin;this.ymax=ymax==null?1.15:ymax;
  }
  X(x){return x*this.W}
  Y(y){return this.H-(y-this.ymin)/(this.ymax-this.ymin)*this.H}
  clear(){
    const c=this.ctx;
    c.fillStyle=PLOT_COLORS.paper;c.fillRect(0,0,this.W,this.H);
    c.strokeStyle=PLOT_COLORS.grid;c.lineWidth=0.5;
    for(let i=1;i<4;i++){
      c.beginPath();c.moveTo(this.W*i/4,0);c.lineTo(this.W*i/4,this.H);c.stroke();
    }
    for(const y of[0,0.5,1]){
      c.beginPath();c.moveTo(0,this.Y(y));c.lineTo(this.W,this.Y(y));c.stroke();
    }
  }
  curve(fn,color,width,dash){
    const c=this.ctx;
    c.strokeStyle=color;c.lineWidth=width||2;c.setLineDash(dash||[]);
    c.beginPath();
    for(let i=0;i<=120;i++){
      const x=i/120,y=fn(x);
      i?c.lineTo(this.X(x),this.Y(y)):c.moveTo(this.X(x),this.Y(y));
    }
    c.stroke();c.setLineDash([]);
  }
  points(xs,ys,color,r){
    const c=this.ctx;c.fillStyle=color;
    for(let i=0;i<xs.length;i++){
      c.beginPath();c.arc(this.X(xs[i]),this.Y(ys[i]),r||3,0,7);c.fill();
    }
  }
  residuals(xs,ys,fn,color){
    const c=this.ctx;c.strokeStyle=color;c.lineWidth=1.5;
    for(let i=0;i<xs.length;i++){
      c.beginPath();c.moveTo(this.X(xs[i]),this.Y(ys[i]));
      c.lineTo(this.X(xs[i]),this.Y(fn(xs[i])));c.stroke();
    }
  }
}

// 損失曲線チャート（複数系列、対数スケール）
function drawLossChart(cv,series,colors,maxEpoch){
  const c=cv.getContext('2d'),W=cv.width,H=cv.height;
  c.fillStyle=PLOT_COLORS.paper;c.fillRect(0,0,W,H);
  let lo=1e9,hi=1e-9;
  for(const s of series)for(const v of s){if(v>0){lo=Math.min(lo,v);hi=Math.max(hi,v)}}
  if(lo>=hi){lo=1e-4;hi=1}
  const llo=Math.log10(lo),lhi=Math.log10(hi);
  c.strokeStyle=PLOT_COLORS.grid;c.lineWidth=0.5;
  for(let i=1;i<4;i++){c.beginPath();c.moveTo(0,H*i/4);c.lineTo(W,H*i/4);c.stroke()}
  series.forEach((s,si)=>{
    if(!s.length)return;
    c.strokeStyle=colors[si];c.lineWidth=2;c.beginPath();
    s.forEach((v,i)=>{
      const x=i/Math.max(1,maxEpoch-1)*W;
      const y=H-(Math.log10(Math.max(v,1e-9))-llo)/(lhi-llo+1e-12)*H;
      i?c.lineTo(x,y):c.moveTo(x,y);
    });
    c.stroke();
  });
}
