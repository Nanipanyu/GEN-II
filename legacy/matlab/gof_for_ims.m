
%%
clc; clear all;
load sim_and_rec.mat T1
load 1;

cc1 = find(T1>=1);
cc2 = find(T1<1);
T2 = T1(cc2);

for j = 1:21
SA_sim=pred_1(:,j);
SA_rec=rec_1(:,j);

    for i=1:13
    p1(i)=SA_sim(i);
    p2(i)=SA_rec(i);
    score(i)=10*exp(-((p1(i)-p2(i))/min(p1(i),p2(i))).^2);
    end
score1(j) = flip(mean(score));
std_score1(j) =flip(std(score));
end

 
figure(1)
subplot(2,1,1)
errorbar(score1, std_score1, 'square', 'MarkerSize', 12, 'MarkerEdgeColor', 'black', 'MarkerFaceColor', 'red');
title('Error Plot of Mean and Standard Deviation');
x=1:21;
set(gca, 'XTick', x, 'XTickLabel', T2);
xlabel('T1',FontSize=12,FontWeight='bold');
ylabel('GOF score',FontSize=12,FontWeight='bold');
yline(4, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(6, '--', 'LineWidth', 1.5, 'Color', 'blue');
yline(8, '--', 'LineWidth', 1.5, 'Color', 'blue');
grid on;    



