// Same workgroups for GLSL and HIPRTC. Each call reads one activation buffer
// and one weight buffer. Keep activations on device across the whole tower.
#ifdef VISION_HIP
extern "C" __global__ void vision(const float* x, const uint* w, float* y, Shape shape) {
    int op=shape.op, rows=shape.rows, cols=shape.cols, inner=shape.inner, gx=shape.gx, groups=shape.groups;
    float eps=shape.eps;
    int lane=int(threadIdx.x), block=int(blockIdx.x);
#else
SHARED float tile[768];
void main() {
    int lane=int(gl_LocalInvocationIndex), block=int(gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x);
#endif
#ifdef VISION_HIP
    SHARED float tile[768];
#endif
    if (block >= groups) return;
    if (op <= 3) {
        // 16 x 16 product with transposed F16 weights and trailing FP32 bias.
        // Op 3 adds the two temporal taps for a still image.
        int i=lane/16, j=lane%16, base=(block%(cols/16))*16;
        int row=block/(cols/16)*16+i;
        float acc=0.0f;
        for (int k=0;k<inner;k+=16) {
            tile[lane]=row<rows ? x[row*inner+k+j] : 0.0f;
            if (j<8) {
                int ix=((base+i)*inner+k)/2+j;
                vec2 pairval=HALF_PAIR(w[ix]);
                if (op==3) {
                    vec2 second=HALF_PAIR(w[ix+inner*cols/2]);
                    pairval.x+=second.x;
                    pairval.y+=second.y;
                }
                tile[256+i*16+j*2]=pairval.x;
                tile[257+i*16+j*2]=pairval.y;
            }
            SYNC();
            for (int u=0;u<16;++u) acc=fma(tile[i*16+u],tile[256+j*16+u],acc);
            SYNC();
        }
        if (row<rows) {
            int dst=row*cols+base+j;
            acc+=AS_FLOAT(w[(op==3 ? inner*cols : inner*cols/2)+base+j]);
            if (op==1) acc+=y[dst];
            if (op==2) acc=0.5f*acc*(1.0f+tanh(0.7978845608028654f*acc*(1.0f+0.044715f*acc*acc)));
            y[dst]=acc;
        }
        return;
    }
    if (op==4 || op==5) {
        // Patch order is 2 x 2 merge groups, then raster order within a group.
        int id=block*256+lane;
        int width=op==4 ? 1152 : 3456;
        int t=id/width, c=id%width;
        if (t>=rows) return;
        int py=(t/4/(gx/2))*2+t%4/2, px=(t/4%(gx/2))*2+t%2;
        if (op==4) {
            float fx=float(px)*47.0f/float(gx-1), fy=float(py)*47.0f/float(rows/gx-1);
            int a=int(fx), b=int(fy);
            float dx=fx-float(a), dy=fy-float(b);
            int p=(b*48+a)*1152+c, sx=a<47 ? 1152 : 0, sy=b<47 ? 48*1152 : 0;
            y[id]=x[id]+AS_FLOAT(w[p])*(1.0f-dx)*(1.0f-dy)+AS_FLOAT(w[p+sx])*dx*(1.0f-dy)
                       +AS_FLOAT(w[p+sy])*(1.0f-dx)*dy+AS_FLOAT(w[p+sx+sy])*dx*dy;
        } else if (c<2304) {
            int j=c%36;
            float theta=float(j<18 ? py : px)*pow(10000.0f,-float(j%18)/18.0f);
            float other=c%72<36 ? -x[id+36] : x[id-36];
            y[id]=x[id]*cos(theta)+other*sin(theta);
        } else y[id]=x[id];
        return;
    }
    if (op==6) {
        int start=block*1152;
        float mean=0.0f, scale=0.0f;
        for (int passid=0;passid<2;++passid) {
            float s=0.0f;
            for (int j=lane;j<1152;j+=256) {
                float v=x[start+j]-mean;
                s+=passid==0 ? v : v*v;
            }
            tile[lane]=s;
            SYNC();
            for (int d=128;d>0;d/=2) {
                if (lane<d) tile[lane]+=tile[lane+d];
                SYNC();
            }
            if (passid==0) mean=tile[0]/1152.0f;
            else scale=1.0f/sqrt(tile[0]/1152.0f+eps);
            SYNC();
        }
        for (int j=lane;j<1152;j+=256)
            y[start+j]=(x[start+j]-mean)*scale*AS_FLOAT(w[j])+AS_FLOAT(w[1152+j]);
        return;
    }
    // Full bidirectional attention. One workgroup per query and head.
    // Merge 256-key tiles with a running softmax to bound shared memory.
    int t=block/16, h=block%16*72;
    float peak=-3.4e38f, total=0.0f, value=0.0f;
    for (int k=0;k<rows;k+=256) {
        int end=rows-k<256 ? rows-k : 256;
        float score=-3.4e38f;
        if (lane<end) {
            score=0.0f;
            for (int j=0;j<72;++j)
                score=fma(x[t*3456+h+j],x[(k+lane)*3456+1152+h+j],score);
            score*=0.11785113019775792f;
        }
        tile[lane]=score;
        SYNC();
        for (int d=128;d>0;d/=2) {
            if (lane<d && tile[lane+d]>tile[lane]) tile[lane]=tile[lane+d];
            SYNC();
        }
        float nextpeak=tile[0]>peak ? tile[0] : peak;
        float factor=exp(peak-nextpeak);
        float prob=lane<end ? exp(score-nextpeak) : 0.0f;
        SYNC();
        tile[lane]=prob;
        tile[256+lane]=prob;
        SYNC();
        for (int d=128;d>0;d/=2) {
            if (lane<d) tile[lane]+=tile[lane+d];
            SYNC();
        }
        total=total*factor+tile[0];
        peak=nextpeak;
        if (lane<72) {
            value*=factor;
            for (int j=0;j<end;++j) value=fma(tile[256+j],x[(k+j)*3456+2304+h+lane],value);
        }
        SYNC();
    }
    if (lane<72) y[t*1152+h+lane]=value/total;
}
