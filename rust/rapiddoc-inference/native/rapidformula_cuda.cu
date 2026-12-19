// FP32 verification block for the RapidFormula-M v1 export. One private stream,
// graph, KV store and cuBLAS handle per Rust decoder. Device zero only.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <memory>
#include <vector>

#define CHECK(expr) do { if ((expr) != 0) throw __LINE__; } while (0)
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
constexpr int cap=2565, head=32, hidden=512, vocab=15343;
__device__ float sum32(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
template<bool maximum=false>
__device__ float reduce(float x) {
    __shared__ float a[32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int i=16;i;i>>=1) {
        float z=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,z):x+z;
    }
    __syncthreads();
    if(!lane) a[warp]=x;
    __syncthreads();
    x=lane<blockDim.x/32?a[lane]:(maximum?-INFINITY:0.f);
    for(int i=16;i;i>>=1) {
        float z=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,z):x+z;
    }
    return x;
}
__global__ void norm(const float* x,const float* w,const float* b,float* out) {
    int j=threadIdx.x,i=blockIdx.x*hidden+j;
    float v=x[i],d=v-reduce(v)/hidden;
    out[i]=d*rsqrtf(reduce(d*d)/hidden+1e-5f)*w[j]+b[j];
}
__global__ void residual(float* x,const float* v,const float* b) {
    int i=blockIdx.x*hidden+threadIdx.x;
    x[i]+=v[i]+b[threadIdx.x];
}
template<bool approximate>
__global__ void gelu(float* x,const float* b,int width){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=x[i]+b[i%width];
    float t=approximate?tanhf(.7978845608f*(v+.044715f*v*v*v)):erff(v*.7071067812f);
    x[i]=.5f*v*(1.f+t);
}
constexpr int max_batch=32, cross_size=12*144*hidden;
struct Lane {
    float *kv, *cross;
    int offset;
};

__global__ void append(float* qkv,const float* bias,const Lane* lanes,int layer) {
    int row=blockIdx.x/3,part=blockIdx.x%3,j=threadIdx.x;
    int idx=blockIdx.x*hidden+j;
    const auto& lane=lanes[row/5];
    float* cache=lane.kv+layer*2*cap*hidden;
    float v=qkv[idx]+bias[part*hidden+j];
    if(!part) qkv[idx]=v;
    else cache[((part-1)*16+j/32)*cap*32+(lane.offset+row%5)*32+j%32]=v;
}
// Each block computes one head of a single query. Only the verified prefix
// and this query's causal predecessors enter the softmax.
template<bool cross>
__global__ void attention(const float* q,const float* bias,const Lane* lanes,
                          int layer,float* out) {
    int row=blockIdx.x/16,h=blockIdx.x%16,t=threadIdx.x,l=t%32,w=t/32;
    const auto& lane=lanes[row/5];
    int n=cross?144:lane.offset+row%5+1;
    constexpr int stride=cross?144:cap;
    const float* kv=(cross?lane.cross:lane.kv)+layer*2*stride*hidden;
    const float* k=kv+h*stride*32;
    const float* v=k+16*stride*32;
    __shared__ float scores[stride],partials[8][32];
    float query=q[row*(cross?512:1536)+h*32+l]+(cross?bias[h*32+l]:0.f);
    float mx=-INFINITY;
    for(int i=w;i<n;i+=8){
        float dot=sum32(query*k[i*32+l])*.1767766953f;
        if(!l)scores[i]=dot;
        mx=fmaxf(mx,dot);
    }
    mx=reduce<true>(mx);
    float den=0;
    for(int i=t;i<n;i+=256){
        float s=expf(scores[i]-mx);
        scores[i]=s;
        den+=s;
    }
    den=reduce(den);
    float acc=0;
    for(int i=w;i<n;i+=8) acc=fmaf(v[i*32+l],scores[i]/den,acc);
    partials[w][l]=acc;
    __syncthreads();
    if(!w){
        float z=0;
        for(int i=0;i<8;i++) z+=partials[i][l];
        out[blockIdx.x*32+l]=z;
    }
}
__global__ void best(const float* x,const float* b,int width,int* ids) {
    int start=blockIdx.x*width;
    float mx=-INFINITY;
    int index=0;
    for(int i=threadIdx.x;i<width;i+=blockDim.x){
        float z=x[start+i]+(b?b[start%2048+i]:0.f);
        if(z>mx){mx=z;index=i;}
    }
    float top=reduce<true>(mx);
    int id=int(-reduce<true>(mx==top?-float(index):-float(width)));
    if(!threadIdx.x) ids[blockIdx.x]=id<width?id:0;
}
__global__ void join(const float* h,const float* map,const int* ids,float* x){
    int r=blockIdx.x,j=threadIdx.x;
    x[r*576+j]=j<512?h[r*512+j]:map[ids[r]*64+j-512];
}

struct Decoder {
    cudaStream_t stream{};
    cublasHandle_t handle{};
    cudaGraphExec_t graphs[max_batch+1]{};
    Lane host[max_batch]{};
    Lane* lanes{};
    float* embeddings{};
    int* results{};
    int rows=5;
    std::vector<float*> allocations;
    float *in,*x,*u,*y,*z,*tmp;
    int *ids;
    std::vector<float*> weights;
    size_t cursor=0;
    float* alloc(size_t count){
        float* p=nullptr;
        CHECK(cudaMalloc(&p,count*sizeof(float)));
        allocations.push_back(p);
        return p;
    }
    ~Decoder(){
        if(stream) cudaStreamSynchronize(stream);
        for(auto g:graphs) if(g) cudaGraphExecDestroy(g);
        if(embeddings) cudaFreeHost(embeddings);
        if(results) cudaFreeHost(results);
        if(handle) cublasDestroy(handle);
        for(auto p:allocations) cudaFree(p);
        if(stream) cudaStreamDestroy(stream);
    }
    void init(const float* const* arrays,const size_t* lengths,size_t count){
        CHECK(cudaSetDevice(0));
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CHECK(cublasCreate(&handle));
        CHECK(cublasSetStream(handle,stream));
        CHECK(cublasSetWorkspace(handle,alloc(1024*1024),4*1024*1024));
        for(size_t i=0;i<count;i++){
            auto p=alloc(lengths[i]);
            CHECK(cudaMemcpy(p,arrays[i],lengths[i]*4,cudaMemcpyHostToDevice));
            weights.push_back(p);
        }
        in=alloc(max_batch*2560);
        lanes=reinterpret_cast<Lane*>(alloc(max_batch*sizeof(Lane)/sizeof(float)));
        ids=(int*)alloc(max_batch*25);
        x=alloc(max_batch*2560);u=alloc(max_batch*5*2048);y=alloc(max_batch*5*vocab);
        z=alloc(max_batch*5*2048);tmp=alloc(max_batch*5*2048);
        CHECK(cudaMallocHost(&embeddings,max_batch*2560*sizeof(float)));
        CHECK(cudaMallocHost(&results,max_batch*25*sizeof(int)));
        reserve(1);
        CHECK(cudaMemsetAsync(in,0,2560*4,stream));
        CHECK(cudaMemsetAsync(host[0].cross,0,cross_size*4,stream));
        CHECK(cudaMemcpyAsync(lanes,host,sizeof(Lane),cudaMemcpyHostToDevice,stream));
        run();
        CHECK(cudaStreamSynchronize(stream));
        capture(1);
    }
    void reserve(int count){
        for(int i=0;i<count;++i){
            if(!host[i].kv) host[i].kv=alloc(12*cap*hidden);
            if(!host[i].cross) host[i].cross=alloc(cross_size);
        }
    }
    void capture(int count){
        if(graphs[count]) return;
        rows=5*count;
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph=nullptr;
        try {run();} catch(...) {
            cudaStreamEndCapture(stream,&graph);
            if(graph) cudaGraphDestroy(graph);
            throw;
        }
        CHECK(cudaStreamEndCapture(stream,&graph));
        auto rc=cudaGraphInstantiate(&graphs[count],graph,0);
        cudaGraphDestroy(graph);
        CHECK(rc);
    }
    float* next(){return weights.at(cursor++);}
    void ln(float* a,float* dst){
        auto w=next();auto b=next();
        norm<<<rows,512,0,stream>>>(a,w,b,dst);
    }
    void mm(float* a,int k,int n,float* dst){
        float one=1,zero=0;
        CHECK(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,rows,k,&one,next(),n,a,k,&zero,dst,n));
    }
    void project(float* a,int k){
        mm(a,k,512,tmp);
        residual<<<rows,512,0,stream>>>(x,tmp,next());
    }
    void run(){
        cursor=0;
        ln(in,x);
        for(int i=0;i<6;i++){
            ln(x,u);mm(u,512,1536,y);
            append<<<3*rows,512,0,stream>>>(y,next(),lanes,i);
            attention<false><<<16*rows,256,0,stream>>>(y,nullptr,lanes,i,z);
            project(z,512);
            ln(x,u);mm(u,512,512,y);
            attention<true><<<16*rows,256,0,stream>>>(y,next(),lanes,i,z);
            project(z,512);
            ln(x,u);mm(u,512,2048,y);
            gelu<false><<<8*rows,256,0,stream>>>(y,next(),2048);
            project(y,2048);
        }
        ln(x,u);mm(u,512,vocab,y);
        best<<<rows,512,0,stream>>>(y,nullptr,vocab,ids);
        join<<<rows,576,0,stream>>>(u,next(),ids,z);
        mm(z,576,384,y);
        gelu<true><<<rows,384,0,stream>>>(y,next(),384);
        mm(y,384,2048,z);
        best<<<4*rows,512,0,stream>>>(z,next(),512,ids+rows);
        CHECK(cudaGetLastError());
    }
    // Device pointers follow the original crop. Compact only the active lane
    // descriptors, never the large attention buffers.
    void step(const Lane* active,int count){
        capture(count);
        CHECK(cudaMemcpyAsync(lanes,active,sizeof(Lane)*count,cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(in,embeddings,2560*count*sizeof(float),cudaMemcpyHostToDevice,stream));
        CHECK(cudaGraphLaunch(graphs[count],stream));
        CHECK(cudaMemcpyAsync(results,ids,25*count*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CHECK(cudaStreamSynchronize(stream));
    }
};
}
API int rapidformula_cuda_create_v1(void** dst,const float* const* arrays,const size_t* lengths,size_t count){
    try{
        auto p=std::make_unique<Decoder>();
        p->init(arrays,lengths,count);
        *dst=p.release();
        return 0;
    }catch(int e){return e;}catch(...){return -1;}
}
API int rapidformula_cuda_step_v1(void* ptr,const float* cross,const float* emb,int offset,int* out){
    try{
        if(offset<0||offset>2559)return -2;
        CHECK(cudaSetDevice(0));
        auto& d=*static_cast<Decoder*>(ptr);
        if(!offset) CHECK(cudaMemcpyAsync(d.host[0].cross,cross,cross_size*4,cudaMemcpyHostToDevice,d.stream));
        d.host[0].offset=offset;
        std::memcpy(d.embeddings,emb,2560*sizeof(float));
        d.step(d.host,1);
        std::memcpy(out,d.results,25*sizeof(int));
        return 0;
    }catch(int e){cudaStreamSynchronize(static_cast<Decoder*>(ptr)->stream);return e;}
}
namespace {
struct Sequence {
    int index, iteration, offset;
    int ids[5];
    bool advance(const int* y,const int* guesses,const int64_t* draft,int* history){
        int j=0;
        while(offset && j<4 && y[j]!=2 && y[j]==ids[j+1]) ++j;
        for(int k=0;k<=j && offset<2560;++k) history[++offset]=y[k];
        if(history[offset]==2 || offset==2560) return false;
        auto repeats=[&](int span,int lo,int hi){
            auto end=history+offset+1;
            for(int k=lo;k<=hi && span+k<=offset+1;++k)
                if(history[offset]==history[offset-k] && std::equal(end-span,end,end-span-k))
                    return true;
            return false;
        };
        if(repeats(96,1,16) || (offset>=241 && iteration%6==0 && repeats(224,17,128)))
            return false;
        ++iteration;
        ids[0]=y[j];
        for(int k=0;k<4;++k){
            auto id=draft[guesses[4*j+k]];
            if(id<0 || id>=vocab) throw -3;
            ids[k+1]=int(id);
        }
        return true;
    }
};
}

// Fixed v1 shapes: per crop cross[12,16,144,32], output[2561] in local
// vocabulary order. Each input owns one output row even after compaction.
API int rapidformula_cuda_batch_v1(void* ptr,const float* const* cross,int count,int width,
    const float* tokens,const float* positions,const int64_t* draft,int* output,int* lengths){
    if(!ptr || !cross || !tokens || !positions || !draft || !output || !lengths ||
       count<1 || count>64 || width<1 || width>max_batch) return -2;
    auto& d=*static_cast<Decoder*>(ptr);
    try {
        CHECK(cudaSetDevice(0));
        d.reserve(std::min(width,count));
        Lane active[max_batch];
        Sequence seq[max_batch]{};
        int next=0;
        for(;;){
            int slots[max_batch], n=0;
            for(int slot=0;slot<width;++slot){
                auto& s=seq[slot];
                if(s.offset==0){
                    if(next==count) continue;
                    s=Sequence{};
                    s.index=next++;
                    output[s.index*2561]=0;
                    CHECK(cudaMemcpyAsync(d.host[slot].cross,cross[s.index],cross_size*4,
                                          cudaMemcpyHostToDevice,d.stream));
                }
                slots[n]=slot;
                active[n]=d.host[slot];
                active[n].offset=s.offset;
                for(int j=0;j<5;++j){
                    auto dst=d.embeddings+(5*n+j)*hidden;
                    auto token=tokens+s.ids[j]*hidden;
                    auto pos=positions+std::min(s.offset+j+2,2561)*hidden;
                    for(int k=0;k<hidden;++k) dst[k]=token[k]+pos[k];
                }
                ++n;
            }
            if(!n) break;
            d.step(active,n);
            for(int i=0;i<n;++i){
                auto& s=seq[slots[i]];
                if(!s.advance(d.results+5*i,d.results+5*n+20*i,draft,output+s.index*2561)){
                    lengths[s.index]=s.offset+1;
                    s.offset=0;
                }
            }
        }
        return 0;
    }catch(int e){cudaStreamSynchronize(d.stream);return e;}
    catch(...){cudaStreamSynchronize(d.stream);return -1;}
}
API void rapidformula_cuda_destroy_v1(void* ptr){
    cudaSetDevice(0);
    delete static_cast<Decoder*>(ptr);
}
