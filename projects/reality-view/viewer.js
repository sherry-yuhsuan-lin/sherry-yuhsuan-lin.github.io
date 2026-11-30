"use strict";
const pivot = window.realityModel?.camera.depth ?? window.realityFusionModel?.camera.depth ?? 1;
let yaw = 0, pitch = 0, distance = pivot, pending = false;
let atPair5 = false;
const renderers = [];
const reset = document.querySelector("#reset");

const vertex = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in uint instance;
layout(location=1) in vec2 corner;
uniform highp sampler2D scene;
uniform mat3 rotation;
uniform vec3 offset;
uniform vec2 size, focal, center;
out vec2 gaussian;
out vec4 color;
void main() {
    int i = int(instance) * 4;
    ivec2 texel = ivec2(i % 1024, i / 1024);
    vec3 p = rotation * texelFetch(scene, texel, 0).xyz + offset;
    if (p.z <= 0.01) { gl_Position = vec4(2,2,2,1); return; }
    vec3 a = texelFetch(scene, texel + ivec2(1,0), 0).xyz;
    vec3 b = texelFetch(scene, texel + ivec2(2,0), 0).xyz;
    mat3 covariance = mat3(a, vec3(a.y,b.x,b.y), vec3(a.z,b.y,b.z));
    vec2 limit = 0.65*size/focal;
    vec2 slope = clamp(p.xy/p.z,-limit,limit);
    vec3 dx = vec3(1,0,-slope.x) * rotation * focal.x/p.z;
    vec3 dy = vec3(0,1,-slope.y) * rotation * focal.y/p.z;
    float xx = dot(dx,covariance*dx) + 0.3;
    float xy = dot(dx,covariance*dy);
    float yy = dot(dy,covariance*dy) + 0.3;
    float l11 = sqrt(xx), l21 = xy/l11;
    float l22 = sqrt(max(0.01, yy-l21*l21));
    gaussian = 3.0 * corner;
    vec2 pixel = focal*p.xy/p.z + center + mat2(l11,l21,0,l22)*gaussian;
    gl_Position = vec4(pixel/size*vec2(2,-2)+vec2(-1,1),0,1);
    color = texelFetch(scene,texel+ivec2(3,0),0);
}`;
const fragment = `#version 300 es
precision highp float;
in vec2 gaussian;
in vec4 color;
out vec4 result;
void main() {
    float alpha = color.a * exp(-0.5*dot(gaussian,gaussian));
    if (alpha < 1.0/255.0) discard;
    result = vec4(color.rgb * alpha, alpha);
}`;

function start(canvas, model, statusText) {
    const gl = canvas.getContext("webgl2", {alpha:false, antialias:false});
    if (!gl || !model) throw new Error("Viewer unavailable");
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader,source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program,shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const uniform = name => gl.getUniformLocation(program,name);
    const locations = Object.fromEntries(["rotation","offset","size","focal","center"].map(k=>[k,uniform(k)]));
    const {camera,data} = model;
    const raw = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    const points = new Float32Array(raw.buffer);
    const count = points.length / 16;
    const height = Math.ceil(count*4/1024);
    const pixels = new Float32Array(height*1024*4);
    pixels.set(points);
    gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,1024,height,0,gl.RGBA,gl.FLOAT,pixels);
    const order = Uint32Array.from({length:count},(_,i)=>i);
    const depths = new Float32Array(count);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1,2,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0,1,gl.UNSIGNED_INT,0,0);
    gl.vertexAttribDivisor(0,1);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);


    let sortedYaw, sortedPitch, sortedPreset;
    function draw() {

        const scale=Math.min(devicePixelRatio,1.5);
        const width=Math.max(1,Math.round(canvas.clientWidth*scale));
        if (canvas.width!==width) canvas.width=width;
        const height=Math.max(1,Math.round(canvas.clientHeight*scale));
        if (canvas.height!==height) canvas.height=height;
        const w=canvas.width,h=canvas.height;
        gl.viewport(0,0,w,h);
        const c=Math.cos(yaw), s=Math.sin(yaw), u=Math.cos(pitch), v=Math.sin(pitch);
        // Column-major world-to-view rotation. Orbit around the initial view's median depth.
        const orbit=[c,v*s,-u*s, 0,u,v, s,-v*c,u*c];
        const origin=[0,0,-pivot];
        let rotation=orbit;
        if (atPair5) {
            // Compose the shared orbit with this model's registered left-camera pose.
            const pose=camera.pair5;
            rotation=pose.rotation.map((_,i)=>{
                const row=i%3, col=i-row;
                return orbit[row]*pose.rotation[col]+orbit[row+3]*pose.rotation[col+1]+orbit[row+6]*pose.rotation[col+2];
            });
            for(let i=0;i<3;i++) origin[i]+=pose.offset[i];
        }
        const translate=row=>orbit[row]*origin[0]+orbit[row+3]*origin[1]+orbit[row+6]*origin[2];
        if (yaw!==sortedYaw || pitch!==sortedPitch || atPair5!==sortedPreset) {
            for(let i=0;i<count;i++) depths[i]=rotation[2]*points[i*16]+rotation[5]*points[i*16+1]+rotation[8]*points[i*16+2];
            order.sort((a,b)=>depths[b]-depths[a]);
            gl.bufferData(gl.ARRAY_BUFFER,order,gl.DYNAMIC_DRAW);
            sortedYaw=yaw; sortedPitch=pitch; sortedPreset=atPair5;
        }
        gl.uniformMatrix3fv(locations.rotation,false,rotation);
        gl.uniform3f(locations.offset,translate(0),translate(1),distance+translate(2));
        gl.uniform2f(locations.size,w,h);
        gl.uniform2f(locations.focal,camera.fx*w/camera.width,camera.fy*h/camera.height);
        gl.uniform2f(locations.center,camera.cx*w/camera.width,camera.cy*h/camera.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
        statusText.hidden=true;
    }
    renderers.push(draw);
    new ResizeObserver(update).observe(canvas);
    update();
}

function update() {
    pitch=Math.max(-1.5,Math.min(1.5,pitch));
    distance=Math.max(pivot*0.1,Math.min(pivot*5,distance));
    if (pending) return;
    pending=true;
    requestAnimationFrame(() => {
        pending=false;
        for (const draw of renderers) draw();
    });
}

const hint = document.querySelector(".drag-hint");
let introFrame;
let introObserver;

function dismissIntro() {
    introObserver?.disconnect();
    cancelAnimationFrame(introFrame);
    hint.hidden = true;
}

function showIntro() {
    hint.hidden = false;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const startTime = performance.now();
    function animate(now) {
        const progress = Math.min(1, (now - startTime) / 1600);
        const sweep = Math.sin(Math.PI * progress) ** 2;
        yaw = 0.14 * sweep;
        hint.querySelector("svg").style.transform = `translateX(${18 * sweep}px)`;
        update();
        if (progress < 1) introFrame = requestAnimationFrame(animate);
        else hint.hidden = true;
    }
    introFrame = requestAnimationFrame(animate);
}

function attachControls(canvas) {
    let drag;
    canvas.onpointerdown=e=>{ dismissIntro(); canvas.setPointerCapture(e.pointerId); drag=[e.clientX,e.clientY]; };
    canvas.onpointermove=e=>{
        if(!drag || !canvas.hasPointerCapture(e.pointerId)) return;
        yaw+=(e.clientX-drag[0])*0.005;
        pitch-=(e.clientY-drag[1])*0.005;
        drag=[e.clientX,e.clientY]; update();
    };
    canvas.onlostpointercapture=()=>{drag=null;};
    canvas.addEventListener("wheel",e=>{dismissIntro(); e.preventDefault(); distance*=Math.exp(Math.sign(e.deltaY)*0.08); update();},{passive:false});
    canvas.onkeydown=e=>{
        switch(e.key) {
            case "ArrowLeft": yaw-=0.05; break;
            case "ArrowRight": yaw+=0.05; break;
            case "ArrowUp": pitch+=0.05; break;
            case "ArrowDown": pitch-=0.05; break;
            case "+": case "=": distance*=0.9; break;
            case "-": distance/=0.9; break;
            default: return;
        }
        dismissIntro(); e.preventDefault(); update();
    };
}

for (const [id, model] of [["visual",window.realityModel],["fusion",window.realityFusionModel]]) {
    const canvas=document.getElementById(id);
    const status=canvas.nextElementSibling;
    try {
        start(canvas,model,status);
        attachControls(canvas);
    } catch (error) {
        console.error(error);
        canvas.hidden=true;
        status.textContent="Interactive view unavailable in this browser.";
    }
}
function selectView(pair5) {
    dismissIntro();
    atPair5=pair5;
    yaw=0; pitch=0; distance=pivot;
    update();
}
document.querySelector("#pair5").onclick=()=>selectView(true);
reset.onclick=()=>selectView(false);

if (renderers.length === 2) {
    introObserver = new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting || entry.intersectionRatio < 0.5) return;
        introObserver.disconnect();
        showIntro();
    }, {threshold: 0.5});
    introObserver.observe(document.querySelector("#visual"));
}
