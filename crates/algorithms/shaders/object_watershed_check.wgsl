@group(0) @binding(0) var<storage,read> current: array<u32>;
@group(0) @binding(1) var<storage,read> previous: array<u32>;
@group(0) @binding(2) var<storage,read> markers: array<u32>;
@group(0) @binding(3) var<storage,read_write> output: array<u32>;
@group(0) @binding(4) var<storage,read> dims: array<u32>;
@group(0) @binding(5) var<storage,read> components: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let w=dims[0]; let h=dims[1]; let count=w*h; var changed=false; var unreached=false; var has_foreground=false; var has_marker=false;
    let offsets=array<vec2<i32>,4>(vec2<i32>(-1,0),vec2<i32>(1,0),vec2<i32>(0,-1),vec2<i32>(0,1));
    for (var i=0u;i<count;i++) {
        let value=current[i]; var boundary=false;
        has_foreground=has_foreground || components[i]!=0u; has_marker=has_marker || markers[i]!=0u;
        if (value>1u && value!=0xffffffffu) {
            let p=vec2<i32>(i32(i%w),i32(i/w));
            for (var j=0u;j<4u;j++) {
                let q=p+offsets[j];
                if (q.x<0 || q.y<0 || q.x>=i32(w) || q.y>=i32(h)) { continue; }
                let other=current[u32(q.y)*w+u32(q.x)];
                if (other>1u && other<value) { boundary=true; }
            }
        }
        output[i]=select(value,0xffffffffu,boundary);
        changed=changed || value!=previous[i]; unreached=unreached || value==0u;
    }
    var status=0u;
    if (unreached) { status=3u; }
    if (changed) { status=1u; }
    if (has_foreground && !has_marker) { status=4u; }
    if (markers[count]!=0u || components[count]!=0u) { status=2u; }
    output[count]=status;
}
