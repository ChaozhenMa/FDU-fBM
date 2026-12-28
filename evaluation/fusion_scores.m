function scores = fusion_scores(ir, vi, fused)
% FUSION_SCORES  Table I protocol on registered uint8 arrays.
% Input order: infrared, visible, fused. Call evaluate_fusion for batches.
% Columns: NMI, Q_Y, Q_AB/F, VIFP, IFC. Requires the bundled vendor paths.
a = gray8(ir);
b = gray8(vi);
f = gray8(fused);
assert(isequal(size(a),size(b),size(f)), 'Input and output sizes differ.');
nmi = 2 * (info_ratio(a,f) + info_ratio(b,f));
qy = yang_score(a,b,f);
qabf = edge_score(a,b,f);
vifp = (vifp_mscale(a,f) + vifp_mscale(b,f)) / 2;
pf = ifc_pad(f);
ifc = (ifcvec(ifc_pad(a),pf) + ifcvec(ifc_pad(b),pf)) / 2;
scores = [nmi, qy, qabf, vifp, ifc];
assert(isreal(scores) && all(isfinite(scores)), 'Undefined metric. Check the images.');
end

function x = gray8(x)
assert(isa(x,'uint8') && any(size(x,3)==[1 3]), 'Expected 8-bit gray or RGB.');
if size(x,3) == 3
    x = rgb2gray(x);
end
x = double(x);
end

function r = info_ratio(x,y)
p = accumarray([x(:),y(:)]+1,1,[256,256]) / numel(x);
independent = sum(p,2) * sum(p,1);
ok = p>0;
mi = sum(p(ok).*log2(p(ok)./independent(ok)));
r = mi / (entropy(uint8(x)) + entropy(uint8(y)));
end

function score = yang_score(a,b,f)
% Valid 7-by-7 windows and population moments. Retain the benchmark's
% nonnegative covariance convention, including the source similarity test.
avg = @(x) (1/49) .* filter2(ones(7),x,'valid');
ma=avg(a); mb=avg(b); mf=avg(f);
va=max(0,avg(a.^2)-ma.^2);
vb=max(0,avg(b.^2)-mb.^2);
vf=max(0,avg(f.^2)-mf.^2);
ab=local_similarity(ma,mb,va,vb,max(0,avg(a.*b)-ma.*mb));
af=local_similarity(ma,mf,va,vf,max(0,avg(a.*f)-ma.*mf));
bf=local_similarity(mb,mf,vb,vf,max(0,avg(b.*f)-mb.*mf));
weight=va./(va+vb);
weight(va+vb==0)=0.5;
values=weight.*af+(1-weight).*bf;
different=ab<0.75;
values(different)=max(af(different),bf(different));
score=mean(values(:));
end

function s = local_similarity(u,v,x,y,covariance)
c=2e-16;
d=sqrt(x).*sqrt(y);
s=((2*u.*v+c).*(2*d+c).*(covariance+c/2)) ./ ...
  ((u.^2+v.^2+c).*(x+y+c).*(d+c/2));
end

function [g,t] = edge_map(x)
kernel=[-1 0 1;-2 0 2;-1 0 1];
dx=conv2(x,kernel,'same');
dy=conv2(x,-kernel','same');
g=sqrt(dx.^2+dy.^2);
t=atan(dy./(dx+eps));
t(dx==0)=pi/2;
end

function total = preservation(g,t,h,u)
ratio=min(g,h)./(max(g,h)+eps);
% The original evaluator uses the fused magnitude itself at equality.
equal=(g==h);
ratio(equal)=h(equal);
alignment=1-abs(t-u)/(pi/2);
strength=0.9994./(1+exp(-15*(ratio-0.5)));
direction=0.9879./(1+exp(-22*(alignment-0.8)));
total=sum(sum(g.*strength.*direction));
end

function q = edge_score(a,b,f)
[ga,ta]=edge_map(a);
[gb,tb]=edge_map(b);
[gf,tf]=edge_map(f);
q=(preservation(ga,ta,gf,tf)+preservation(gb,tb,gf,tf))/sum(sum(ga+gb));
end

function y = ifc_pad(x)
% Symmetric extension excluding the outer edge, with constant corner blocks.
n=size(x);
extra=max(128,32*ceil(n/32))-n;
if ~any(extra)
    y=x;
    return
end
before=ceil(extra/2);
after=extra-before;
rows=[1+min(n(1)-1,before(1):-1:1),1:n(1),n(1)-min(n(1)-1,1:after(1))];
cols=[1+min(n(2)-1,before(2):-1:1),1:n(2),n(2)-min(n(2)-1,1:after(2))];
y=x(rows,cols);
for i=1:2
    for j=1:2
        r={1:before(1),numel(rows)-after(1)+1:numel(rows)};
        c={1:before(2),numel(cols)-after(2)+1:numel(cols)};
        ri=[min(2,n(1)),max(1,n(1)-1)];
        ci=[min(2,n(2)),max(1,n(2)-1)];
        y(r{i},c{j})=x(ri(i),ci(j));
    end
end
end
