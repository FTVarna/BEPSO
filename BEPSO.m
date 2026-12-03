function fmin = BEPSO(fhd, fId, n, d, range)
%BEPSO Minimise a bounded objective using biased eavesdropping PSO.
%   fmin = BEPSO(fhd, fId, n, d, [LB UB]) returns the best cost found.
%   The objective receives d-by-n positions and a function identifier,
%   and returns one cost per particle as a row or column vector.
%
%   Implemented by Fevzi Tugrul Varna, University of Sussex, 2021.
%   F. T. Varna and P. Husbands, "Biased Eavesdropping Particles: A Novel
%   Bio-inspired Heterogeneous Particle Swarm Optimisation Algorithm,"
%   IEEE SSCI, 2021. https://doi.org/10.1109/SSCI50451.2021.9660113

validateattributes(n, {'numeric'}, {'scalar','integer','positive','even'}, mfilename, 'n');
rng('shuffle');

lower = range(1);
upper = range(2);
maxSpeed = 0.15 * (upper - lower);
minRadius = 0.01 * (upper - lower) * d;
maxRadius = 0.10 * (upper - lower) * d;
midRadius = (minRadius + maxRadius) / 2;
receiverLimit = round(n / 8);
biasThreshold = 20;

maxIter = 1e4 * d / n;
iterations = 1:maxIter;
inertia = 0.99 + (0.20 - 0.99) * (1 ./ (1 + exp(-5 * (2 * iterations / maxIter - 1))));
c1 = 2.5 - iterations * 2 / maxIter;
c2 = 0.5 + iterations * 2 / maxIter;
% The original call mutation uses time step 1 for every transmission.
mutationScale = (1 - 1 / maxIter)^5;

bias = randi([-1 1], n, 1);
positive = zeros(n, 1);
negative = zeros(n, 1);
guided = false(n, 1);
guidance = zeros(n, d);
multiSwarm = false;
groupId = zeros(n, 1);
inGroupA = false(n, 1);

V = zeros(n, d);
X = unifrnd(lower, upper, [n, d]);
PX = X;
F = reshape(feval(fhd, X', fId), 1, n);
PF = F;
meanFitness = mean(F);
previousFitness = zeros(1, n);
[fmin, GX] = updateGlobalBest(Inf, [], PF, PX);

for t = iterations
    early = t < 0.9 * maxIter;
    if nnz(bias) >= 0.8 * n
        bias(:) = 0;
        positive(:) = 0;
        negative(:) = 0;
    end

    if mod(t, 20) == 0
        multiSwarm = ~multiSwarm;
        if multiSwarm
            groupId = bias + 2;  % Freeze membership until this phase ends.
        end
    end
    if early && multiSwarm
        localBest = groupBestPositions(groupId, X, F);
    end

    % Both single- and multi-swarm broadcasts use this two-group split.
    if early && (t == 1 || mod(t, 10) == 0)
        order = randperm(n);
        inGroupA(:) = false;
        inGroupA(order(1:n/2)) = true;
    end
    previousX = X;
    lowWeight = max(inertia(t) - 0.15, 0.20);
    highWeight = min(inertia(t) + 0.15, 0.99);
    for i = 1:n
        if F(i) >= meanFitness
            w = highWeight;
        else
            w = lowWeight;
        end
        guide = GX;
        if early && multiSwarm
            guide = localBest(groupId(i), :);
        elseif early && guided(i)
            guide = guidance(i, :);
            if bias(i) == 0
                response = 0.01 * (F(i) - previousFitness(i))^2;
                if F(i) < previousFitness(i)
                    positive(i) = positive(i) + response;
                else
                    negative(i) = negative(i) - response;
                end
                if negative(i) <= -biasThreshold
                    bias(i) = -1;
                elseif positive(i) >= biasThreshold
                    bias(i) = 1;
                end
            end
            guided(i) = false;
        end

        velocity = w * V(i, :) ...
            + c1(t) * rand(1, d) .* (PX(i, :) - X(i, :)) ...
            + c2(t) * rand(1, d) .* (guide - X(i, :));
        V(i, :) = min(max(velocity, -maxSpeed), maxSpeed);
        X(i, :) = min(max(X(i, :) + V(i, :), lower), upper);
    end

    previousFitness = F;
    F = reshape(feval(fhd, X', fId), 1, n);
    meanFitness = mean(F);
    improved = F < PF;
    PX(improved, :) = X(improved, :);
    PF(improved) = F(improved);
    [fmin, GX] = updateGlobalBest(fmin, GX, PF, PX);

    if early
        % Later senders can overwrite guidance received earlier in this batch.
        for sender = find(F < previousFitness)
            origin = X(sender, :) + rand * (previousX(sender, :) - X(sender, :));
            distance = sqrt(sum((X - origin).^2, 2));
            if randi([0 1]) == 0 || F(sender) < meanFitness
                radius = unifrnd(minRadius, midRadius);
            else
                radius = unifrnd(midRadius, maxRadius);
            end
            receivers = nearestReceivers(distance, radius, receiverLimit);
            if isempty(receivers)
                continue
            end
            calls = mutateCalls(X(sender, :), numel(receivers), lower, upper, mutationScale);
            for k = 1:numel(receivers)
                id = receivers(k);
                % A self-reception follows the different-group rule.
                sameGroup = id ~= sender && inGroupA(id) == inGroupA(sender);
                acceptCall = bias(id) == 1 || (sameGroup && bias(id) == 0) ...
                    || (~sameGroup && bias(id) == -1);
                if acceptCall
                    guidance(id, :) = calls(k, :);
                else
                    guidance(id, :) = alternativeGuide(receivers, X, sender);
                end
                guided(id) = true;
            end
        end
    end
end
end

function receivers = nearestReceivers(distance, radius, limit)
% Preserve swarm order for delivery and favour smaller IDs on cutoff ties.
receivers = find(distance < radius);
if limit == 0
    receivers = receivers([]);
elseif numel(receivers) > limit
    eligible = distance(receivers);
    cutoff = kthDistance(eligible, limit);
    keep = eligible < cutoff;
    ties = find(eligible == cutoff, limit - nnz(keep), 'first');
    keep(ties) = true;
    receivers = receivers(keep);
end
end

function cutoff = kthDistance(values, rank)
% Median-of-medians selection finds one order statistic in linear time.
% Sort only groups of five or a small, fixed-size terminal array.
while numel(values) > 32
    nGroups = floor(numel(values) / 5);
    groups = sort(reshape(values(1:5*nGroups), 5, nGroups), 1);
    pivot = kthDistance(groups(3, :), ceil(nGroups / 2));
    below = values < pivot;
    nBelow = nnz(below);
    if rank <= nBelow
        values = values(below);
    else
        above = values > pivot;
        nAtOrBelow = numel(values) - nnz(above);
        if rank <= nAtOrBelow
            cutoff = pivot;
            return
        end
        values = values(above);
        rank = rank - nAtOrBelow;
    end
end
values = sort(values);
cutoff = values(rank);
end

function [best, position] = updateGlobalBest(best, position, PF, PX)
% Strict improvement retains the incumbent when costs tie.
[cost, id] = min(PF);
if cost < best
    best = cost;
    position = PX(id, :);
end
end

function localBest = groupBestPositions(groupId, X, F)
% Each occupied bias group follows its best current position.
localBest = zeros(3, size(X, 2), 'like', X);
for group = 1:3
    members = find(groupId == group);
    if ~isempty(members)
        [~, slot] = min(F(members));
        localBest(group, :) = X(members(slot), :);
    end
end
end

function guide = alternativeGuide(receivers, X, sender)
n = size(X, 1);
if numel(receivers) > 4
    ids = receivers(randperm(numel(receivers), 4));
    first = X(ids(1), :) + rand * (X(ids(2), :) - X(ids(1), :));
    second = X(ids(3), :) + rand * (X(ids(4), :) - X(ids(3), :));
    guide = mean([first; second], 1);
elseif randi([2 3]) == 2
    order = randperm(n);
    firstOutside = find(~ismember(order, receivers), 1);
    guide = X(order(firstOutside), :);
else
    sample = randperm(n, n/2);
    dissimilarity = zeros(size(sample));
    for k = 1:numel(sample)
        dissimilarity(k) = immse(X(sample(k), :), X(sender, :));
    end
    [~, slot] = max(dissimilarity);
    guide = X(sample(slot), :);
end
end

function calls = mutateCalls(position, count, lower, upper, scale)
% Generate all calls before any receiver selects an alternative guide.
d = numel(position);
calls = repmat(position, count, 1);
for i = 1:count
    for j = 1:d
        if rand < 0.1
            % Keep the coordinate draws without constructing a d-by-d matrix.
            draws = rand(1, d);
            if round(rand) == 0
                calls(i, j) = position(j) + draws(j) * (upper - position(j)) * scale;
            else
                calls(i, j) = position(j) - draws(j) * (position(j) - lower) * scale;
            end
        end
    end
end
end
