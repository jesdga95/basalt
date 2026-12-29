#pragma once
// Streaming BF16 index scores, adapted from the NInfer scorer (Apache-2.0, see THIRD_PARTY_LICENSES).
// A sample sets a gate, never a final selection. Underfilled or overflowing rows replay all blocks.
namespace basalt::kernels::qsa_stream {
constexpr int W=2051, MaxB=32768, LD=1280, MaxQ=256;
constexpr int Bins=2048, Base=122*128, Limit=128;
struct Work {
    int hist[Bins],sums[32],cut,count,needed,found,last;
    unsigned mask[1024],boundary[Limit],value[Limit];
};
__device__ __forceinline__ int inclusive(int x){
    #pragma unroll
    for(int d=1;d<32;d*=2){int v=__shfl_up_sync(~0u,x,d);if((threadIdx.x&31)>=d)x+=v;}
    return x;
}
template<int T> __device__ __forceinline__ int before(int x,Work& w){
    int lane=threadIdx.x&31,warp=threadIdx.x/32,y=inclusive(x);
    if(lane==31)w.sums[warp]=y;
    __syncthreads();
    if(!warp){int v=lane<T/32?w.sums[lane]:0;int pre=inclusive(v)-v;w.sums[lane]=pre;}
    __syncthreads();return w.sums[warp]+y-x;
}
__device__ __forceinline__ unsigned bits(float x){return __float_as_uint(x+0.f);}

// Wide or bottom bin: exact radix order statistic, then stable tie rank by
// bitmap word. Cold passes read only completed scores. All cost stays in CTA.
template<int T,int R> __device__ __noinline__ void full(const float* sc,int n,int k,Work& w){
    int t=threadIdx.x;unsigned prefix=0,mask=0;
    for(int b=24;b>=0;b-=8){
        if(t<256)w.hist[t]=0;
        __syncthreads();
        for(int i=t;i<n;i+=T){
            unsigned x=bits(sc[i]);if((x&mask)==prefix)atomicAdd(&w.hist[(x>>b)&255],1);
        }
        __syncthreads();
        int v=t<256?w.hist[255-t]:0;
        int pre=before<T>(v,w);
        if(pre<k&&pre+v>=k){w.cut=255-t;w.needed=k-pre;}
        __syncthreads();prefix|=unsigned(w.cut)<<b;mask|=255u<<b;k=w.needed;
        __syncthreads();
    }
    for(int i=t;i<T*R;i+=T){
        unsigned word=__ballot_sync(~0u,i<n&&bits(sc[i])==prefix);
        if(!(t&31))w.mask[i/32]=word;
    }
    __syncthreads();
    unsigned ties=t<T*R/32?w.mask[t]:0;
    int pre=before<T>(__popc(ties),w);
    if(pre<k&&pre+__popc(ties)>=k){
        for(int j=pre+1;j<k;j++)ties&=ties-1;
        w.last=t*32+__ffs(ties)-1;
    }
    __syncthreads();
    for(int i=t;i<T*R;i+=T){
        unsigned x=i<n?bits(sc[i]):0;
        unsigned word=__ballot_sync(~0u,i<n&&(x>prefix||(x==prefix&&i<=w.last)));
        if(!(t&31))w.mask[i/32]=word;
    }
}

constexpr int Cap=2048, Stripes=32, Local=96, Target=64, Sample=MaxB/16;
struct State {unsigned gate;int count,spill,reason;};
enum Reason { Accepted, TooFew, StripeFull, RowFull, Crowded, Identity };
__device__ inline int sampled(int n){return (n/128)*8+((n%128)<8?n%128:8);}
__device__ inline int panel(int i){return (i/8)*128+i%8;}
__device__ inline int other(int i){return (i/120)*128+8+i%120;}
__device__ inline int bucket(unsigned x){int b=int(x>>16)-Base;return b<0?0:b>=Bins?Bins-1:b;}
__device__ inline unsigned bottom(int b){return b?unsigned(Base+b)<<16:0u;}
static_assert(sizeof(State)==16 && Cap==Sample && Stripes*32==1024);

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif

    return r;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif

}

enum Pass { Pilot, Stream, Replay };
struct Data {
    const float *key,*q;
    const int *step;
    float *scores,*pilot;
    uint2 *pairs;
    State *state;
    int rows,pitch;
};
template<Pass P> __device__ __forceinline__ int extent(int n){
    if constexpr(P==Pilot)return sampled(n);
    if constexpr(P==Stream)return n-sampled(n);
    return n;
}
template<Pass P> __device__ __forceinline__ int physical(int b){
    if constexpr(P==Pilot)return panel(b);
    if constexpr(P==Stream)return other(b);
    return b;
}
template<Pass P> __global__ __launch_bounds__(256,2) void score(Data d){
    __shared__ __align__(16) uint16_t sm[2][32*136];
    __shared__ uint2 staging[P==Stream?32*Local:1];
    __shared__ int used[32];
    int t=threadIdx.x,warp=t/32,lane=t%32,g=lane/4,l=lane%4;
    int base=32*blockIdx.y,end=min(base+32,d.rows);
    int hi=extent<P>(d.step[4*(end-1)+2]);
    int first=blockIdx.x*32,stride=gridDim.x*32;
    if(first>=hi)return;
    if constexpr(P==Replay){
        bool bad=t<32&&base+t<end&&d.state[base+t].reason>0&&d.state[base+t].reason!=Identity;
        if(!__syncthreads_or(bad))return;
    }
    if constexpr(P==Stream)if(t<32)used[t]=0;
    unsigned a[8][4],gate[2];int qr[2],nb[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        int r=base+warp*4+g/4+2*h;qr[h]=r;
        nb[h]=r<end?extent<P>(d.step[4*r+2]):0;
        if constexpr(P==Replay)if(r<end&&(d.state[r].reason==Accepted||d.state[r].reason==Identity))nb[h]=0;
        if constexpr(P==Stream)gate[h]=r<end?d.state[r].gate:~0u;
        auto p=(const float2*)(d.q+512*min(r,end-1)+128*(g%4)+2*l);
        #pragma unroll
        for(int k=0;k<8;k++){
            float2 x=p[8*k],y=p[8*k+4];a[k][h]=bf2(x.x,x.y);a[k][2+h]=bf2(y.x,y.y);
        }
    }
    float4 pf[4];
    auto load=[&](int pos){
        #pragma unroll
        for(int i=0;i<4;i++){
            int b=pos+warp+8*i;
            pf[i]=b<hi?__ldg((const float4*)(d.key+LD*physical<P>(b))+lane):make_float4(0,0,0,0);
        }
    };
    auto stash=[&](int buf){
        #pragma unroll
        for(int i=0;i<4;i++){
            float4 x=pf[i];auto p=(uint2*)(sm[buf]+(warp+8*i)*136);
            p[lane]=make_uint2(bf2(x.x,x.y),bf2(x.z,x.w));
        }
    };
    load(first);stash(0);__syncthreads();
    int buf=0;
    for(int pos=first;pos<hi;pos+=stride,buf^=1){
        if(pos+stride<hi)load(pos+stride);
        float c[4][4]={};
        #pragma unroll
        for(int k=0;k<8;k++){
            #pragma unroll
            for(int f=0;f<4;f++){
                auto p=(const unsigned*)(sm[buf]+(8*f+g)*136+k*16+l*2);
                mma_bf16(c[f],a[k],p[0],p[4]);
            }
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            float v[2];
            #pragma unroll
            for(int p=0;p<2;p++){
                float x=fmaxf(c[2*p][j],0.f),y=fmaxf(c[2*p+1][j],0.f);
                v[p]=((g&1)?y:x)+__shfl_xor_sync(~0u,(g&1)?x:y,4);
            }
            float sum=((g&2)?v[1]:v[0])+__shfl_xor_sync(~0u,(g&2)?v[0]:v[1],8);
            int h=j/2,r=qr[h],b=pos+8*(g%4)+2*l+j%2;
            if(b<nb[h]){
                if constexpr(P==Replay)d.scores[r*d.pitch+physical<P>(b)]=sum;
                if constexpr(P==Pilot)d.pilot[r*Sample+b]=sum;
                if constexpr(P==Stream){
                    unsigned x=bits(sum);
                    if(x>=gate[h]){
                        int at=atomicAdd(&used[r-base],1);

                        uint2 pair=make_uint2(x,physical<P>(b));
                        if(at<Local)staging[(r-base)*Local+at]=pair;
                        else {
                            // Same counter as the final contiguous reservations. The merge
                            // reads nothing until all CTAs complete; count>Cap forces replay.
                            int extra=atomicAdd(&d.state[r].count,1);
                            if(extra<Cap)d.pairs[r*Cap+extra]=pair;
                        }
                    }
                }
            }
        }
        if(pos+stride<hi)stash(1-buf);
        __syncthreads();
    }
    if constexpr(P==Stream){
        // One contiguous reservation per nonempty (query,stripe).
        for(int j=warp;j<end-base;j+=8){
            int r=base+j,m=used[j],num=min(m,Local),offset=0;
            if(!lane&&num){
                offset=atomicAdd(&d.state[r].count,num);
                if(m>Local)atomicAdd(&d.state[r].spill,m-Local);
            }
            offset=__shfl_sync(~0u,offset,0);
            for(int i=lane;i<num&&offset+i<Cap;i+=32)d.pairs[r*Cap+offset+i]=staging[j*Local+i];
        }
    }
}
template<int T> __device__ __forceinline__ void threshold(Work& w,int k){
    int t=threadIdx.x;
    if(!t){w.cut=0;w.count=0;w.needed=k;w.found=0;}
    __syncthreads();
    constexpr int L=Bins/T;
    int hi=Bins-1-t*L,sum=0;
    #pragma unroll
    for(int j=0;j<L;j++)sum+=w.hist[hi-j];
    int pre=before<T>(sum,w);
    if(pre<k&&pre+sum>=k){
        for(int j=0;j<L;j++){
            int m=w.hist[hi-j];
            if(pre+m>=k){w.cut=hi-j;w.needed=k-pre;w.count=m;break;}
            pre+=m;
        }
    }
    __syncthreads();
}
__global__ void gate_rows(Data d){
    constexpr int T=256;
    __shared__ Work w;
    int r=blockIdx.x,t=threadIdx.x,n=sampled(d.step[4*r+2]);
    for(int i=t;i<Bins;i+=T)w.hist[i]=0;
    __syncthreads();
    unsigned x[Sample/T];
    #pragma unroll
    for(int j=0;j<Sample/T;j++){
        int i=t+T*j;x[j]=i<n?bits(d.pilot[r*Sample+i]):0;
        int b=bucket(x[j]);if(b)atomicAdd(&w.hist[b],1);
    }
    threshold<T>(w,Target);
    unsigned lo=bottom(w.cut);
    #pragma unroll
    for(int j=0;j<Sample/T;j++){
        int i=t+T*j;
        if(i<n&&x[j]>=lo){int p=atomicAdd(&w.found,1);d.pairs[Cap*r+p]=make_uint2(x[j],panel(i));}
    }
    __syncthreads();
    if(!t)d.state[r]=State{lo,w.found,0,Accepted};
}

__global__ void merge_rows(Data d,int* ids){
    constexpr int T=512;
    __shared__ Work w;
    int r=blockIdx.x,t=threadIdx.x,nv=d.step[4*r+1],tail=nv%4;
    int k=(W-tail+3)/4,take=W-tail-4*(k-1);
    int count=d.state[r].count;
    int* dst=ids+r*W;
    int reason=nv<=W?Identity:count>Cap?RowFull:count<k?TooFew:Accepted;
    if(reason){
        if(!t)d.state[r].reason=reason;
        if(reason==Identity)for(int j=t;j<nv;j+=T)dst[j]=j;
        return;
    }
    for(int i=t;i<Bins;i+=T)w.hist[i]=0;
    w.mask[t]=w.mask[t+T]=0;
    __syncthreads();
    uint2 pairs[Cap/T];
    #pragma unroll
    for(int j=0;j<Cap/T;j++){
        int i=t+j*T;pairs[j]=i<count?d.pairs[r*Cap+i]:make_uint2(0,0);
        int b=bucket(pairs[j].x);if(b)atomicAdd(w.hist+b,1);
    }
    threshold<T>(w,k);
    if(!w.cut||w.count>Limit){if(!t)d.state[r].reason=Crowded;return;}
    #pragma unroll
    for(int j=0;j<Cap/T;j++){
        unsigned id=pairs[j].y,x=pairs[j].x;int b=bucket(x);
        if(b>w.cut)atomicOr(w.mask+id/32,1u<<(id%32));
        if(b==w.cut){int i=atomicAdd(&w.found,1);w.value[i]=x;w.boundary[i]=id;}
    }
    __syncthreads();
    if(t<w.count){
        unsigned x=w.value[t],id=w.boundary[t];int rank=0;
        for(int i=0;i<w.count;i++)rank+=w.value[i]>x||(w.value[i]==x&&w.boundary[i]<id);
        if(rank<w.needed)atomicOr(w.mask+id/32,1u<<(id%32));
        if(rank+1==w.needed)w.last=id;
    }
    __syncthreads();
    unsigned lo=w.mask[2*t],hi=w.mask[2*t+1];
    int run=before<T>(__popc(lo)+__popc(hi),w);
    for(int h=0;h<2;h++){
        unsigned a=h?hi:lo;
        while(a){
            int b=64*t+32*h+__ffs(a)-1;a&=a-1;
            int off=4*run++-(b>w.last?4-take:0);
            for(int j=0;j<(b==w.last?take:4);j++)dst[off+j]=4*b+j;
        }
    }
    if(t<tail)dst[W-tail+t]=nv-tail+t;
}
template<int T,int R> __global__ __launch_bounds__(T) void recovery(const float* __restrict__ scores,
        const int* __restrict__ step,int pitch,int* __restrict__ ids,int* __restrict__ path,const State* state){
    if(state[blockIdx.x].reason==Accepted||state[blockIdx.x].reason==Identity)return;
    static_assert(R<=32 && Bins%T==0);
    __shared__ Work w;
    int row=blockIdx.x,t=threadIdx.x,nv=step[row*4+1],n=nv/4,tail=nv%4;
    const float* sc=scores+row*pitch;int* dst=ids+row*W;
    if(nv<=W){
        for(int j=t;j<nv;j+=T)dst[j]=j;
        if(!t&&path)path[row]=-1;
        return;
    }
    // Native part pins tail, so take ceil((width-tail)/4) complete blocks
    // with the weakest contributing only its low cells (all four for t=3).
    int k=(W-tail+3)/4,take=W-tail-4*(k-1);
    if(!t){w.cut=0;w.count=0;w.found=0;w.needed=k;}
    for(int i=t;i<Bins;i+=T)w.hist[i]=0;
    __syncthreads();
    unsigned x[R];
    #pragma unroll
    for(int j=0;j<R;j++){
        int i=t+j*T;x[j]=i<n?bits(sc[i]):0;
        int b=min(Bins-1,int(x[j]>>16)-Base);
        if(b>0)atomicAdd(&w.hist[b],1); // avoid contention on the mass at zero
    }
    __syncthreads();
    constexpr int L=Bins/T;
    int first=Bins-1-t*L,total=0;
    #pragma unroll
    for(int j=0;j<L;j++)total+=w.hist[first-j];
    int pre=before<T>(total,w);
    if(pre<k&&pre+total>=k){
        for(int j=0;j<L;j++){
            int m=w.hist[first-j];
            if(pre+m>=k){w.cut=first-j;w.needed=k-pre;w.count=m;break;}
            pre+=m;
        }
    }
    __syncthreads();
    int count=w.count,cut=w.cut,need=w.needed;
    bool cold=!cut||count>Limit;
    if(!t&&path)path[row]=cold?0:count;
    __syncthreads();
    if(cold)full<T,R>(sc,n,k,w);
    else {
        unsigned lo=unsigned(Base+cut)<<16;
        unsigned hi=cut==Bins-1?~0u:lo+65536u;
        #pragma unroll
        for(int j=0;j<R;j++){
            unsigned v=x[j];
            unsigned word=__ballot_sync(~0u,v>=hi);
            if(!(t&31))w.mask[j*(T/32)+t/32]=word;
            if(v>=lo&&v<hi){int slot=atomicAdd(&w.found,1);w.boundary[slot]=j*T+t;w.value[slot]=v;}
        }
        __syncthreads();
        if(t<count){
            unsigned i=w.boundary[t],v=w.value[t];int rank=0;
            for(int j=0;j<count;j++)rank+=w.value[j]>v||(w.value[j]==v&&w.boundary[j]<i);
            if(rank<need)atomicOr(w.mask+i/32,1u<<(i%32));
            if(rank+1==need)w.last=i;
        }
    }
    __syncthreads();
    unsigned word=t<T*R/32?w.mask[t]:0;
    int run=before<T>(__popc(word),w),last=w.last;
    while(word){
        int b=t*32+__ffs(word)-1;word&=word-1;
        int off=4*run++-(b>last?4-take:0);
        for(int j=0;j<(b==last?take:4);j++)dst[off+j]=4*b+j;
    }
    if(t<tail)dst[W-tail+t]=4*n+t;
}

struct Buffer {
    float pilot[MaxQ*Sample];
    uint2 pairs[MaxQ*Cap];
    State states[MaxQ];
};
}  // namespace basalt::kernels::qsa_stream
