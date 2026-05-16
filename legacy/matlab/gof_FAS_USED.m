clc; clear all;
load rec_FAS_NS.mat
load sim_FAS_NS.mat
score2 = zeros(1,5);
std_score2 = score2;

% KATNP
f1 = 0.02:0.001:0.2;
katnp_rec = interp1(KATNP(:,1), KATNP(:,3), f1);
katnp_sim = interp1(katnp(:,1), katnp(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=katnp_rec(i);
    p2(i)=katnp_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score2(1)=(mean(score11));
std_score2(1)=(std(score11));

% KTP

f1 = 0.05:0.001:0.21;
ktp_rec = interp1(KTP(:,1), KTP(:,3), f1);
ktp_sim = interp1(ktp(:,1), ktp(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ktp_rec(i);
    p2(i)=ktp_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score2(2)=(mean(score11));
std_score2(2)=(std(score11));

% ptn

f1 = 0.07:0.001:0.5;
ptn_rec = interp1(PTN(:,1), PTN(:,3), f1);
ptn_sim = interp1(ptn(:,1), ptn(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ptn_rec(i);
    p2(i)=ptn_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score2(3)=(mean(score11));
std_score2(3)=(std(score11));

% thm

f1 = 0.07:0.001:0.5;
thm_rec = interp1(THM(:,1), THM(:,3), f1);
thm_sim = interp1(thm(:,1), thm(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ptn_rec(i);
    p2(i)=ptn_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score2(4)=(mean(score11));
std_score2(4)=(std(score11));

%tvu
f1 = 0.07:0.001:0.5;
tvu_rec = interp1(TVU(:,1), TVU(:,3), f1);
tvu_sim = interp1(tvu(:,1), tvu(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=tvu_rec(i);
    p2(i)=tvu_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score2(5)=(mean(score11));
std_score2(5)=(std(score11));



%% KATNP EW 
clear p1 p2 f1
load rec_FAS_EW.mat
load sim_FAS_EW.mat
score1 = zeros(1,5);
std_score1= score1;
f1 = 0.02:0.001:0.3;
katnp_rec = interp1(KATNP(:,1), KATNP(:,3), f1);
katnp_sim = interp1(katnp(:,1), katnp(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=katnp_rec(i);
    p2(i)=katnp_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score1(1)=(mean(score11));
std_score1(1)=(std(score11));

%% KTP
f1 = 0.05:0.001:0.21;
ktp_rec = interp1(KTP(:,1), KTP(:,3), f1);
ktp_sim = interp1(ktp(:,1), ktp(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ktp_rec(i);
    p2(i)=ktp_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score1(2)=(mean(score11));
std_score1(2)=(std(score11));

%% ptn
f1 = 0.07:0.001:0.5;
ptn_rec = interp1(PTN(:,1), PTN(:,3), f1);
ptn_sim = interp1(ptn(:,1), ptn(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ptn_rec(i);
    p2(i)=ptn_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score1(3)=(mean(score11));
std_score1(3)=(std(score11));

%% thm

f1 = 0.07:0.001:0.5;
thm_rec = interp1(THM(:,1), THM(:,3), f1);
thm_sim = interp1(thm(:,1), thm(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=ptn_rec(i);
    p2(i)=ptn_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score1(4)=(mean(score11));
std_score1(4)=(std(score11));

%% tvu

f1 = 0.07:0.001:0.5;
tvu_rec = interp1(TVU(:,1), TVU(:,3), f1);
tvu_sim = interp1(tvu(:,1), tvu(:,3), f1);
p1 = zeros(1,size(f1,2));
p2 = p1;
for i=1:size(f1,2)
    p1(i)=tvu_rec(i);
    p2(i)=tvu_sim(i);
    score11(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
end
score1(5)=(mean(score11));
std_score1(5)=(std(score11));

figure(1)       
subplot(3,1,1)
errorbar(score2, std_score2, 'square', 'MarkerSize', 12, 'MarkerEdgeColor', 'black', 'MarkerFaceColor', 'red');
yline(4, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(6, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(8, '--', 'LineWidth', 1.5, 'Color', 'blue');

subplot(3,1,2)
errorbar(score1, std_score1, 'square', 'MarkerSize', 12, 'MarkerEdgeColor', 'black', 'MarkerFaceColor', 'red');
yline(4, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(6, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(8, '--', 'LineWidth', 1.5, 'Color', 'blue');
