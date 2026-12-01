---
title: "Reinforcement Learning"
slides: true
---
<nav class="menu">
    <ul>
        <li class="home"><a href="/">Home</a></li>
        <li class="name">Reinforcement Learning</li>
                <li><a href="#video-000">The abstract task</a></li>
                <li><a href="#video-024">Random search and policy gradients</a></li>
                <li><a href="#video-055">Deep Q learning</a></li>
        <li class="pdf"><a href="https://dlvu.github.io/pdfs/lecture10.reinforcementlearning.pdf">PDF</a></li>
    </ul>
</nav>

<article class="slides">

        <section class="video" id="video-000">
            <a class="slide-link" href="https://dlvu.github.io/rl#video-0">link here</a>
               <iframe
                    src="https://www.youtube.com/embed/EEqO13EKuFg"
                    title="YouTube video player"
                    frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowfullscreen>
               </iframe>
        </section>


       <section id="slide-001">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-001" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0001.svg" class="slide-image" />

            <figcaption>
            <p    >In this lecture we’ll look at <strong>reinforcement learning</strong>. Reinforcement learning is first and foremost an <em>abstract task</em>: like regression, classification or recommendation.<br></p><p    ><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-002">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-002" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0002.svg" class="slide-image" />

            <figcaption>
            <p    >For most of the course, we have been discussing <strong>offline learning</strong>. We simplified the problem of learning by assuming that we have a training set from which we learn a model once. We reduced the problem of adaptive intelligence by removing the idea of interacting with an outside world, and by removing the idea of continually learning and acting at the same time.<br></p><p    >Sometimes those aspects cannot be reduced away. In such cases we can use the framework of <strong>reinforcement Learning</strong>. Reinforcement learning is the practice of training agents (e.g. robots) that interact with a dynamic world, and to train them to learn <em>while</em> they’re interacting.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-003">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-003" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0003.svg" class="slide-image" />

            <figcaption>
            <p    >Reinforcement learning (RL) is an <strong>abstract task</strong>, and it is one of the most generic abstract tasks available.. Almost any learning problem you encounter can be modelled as a reinforcement learning problem.<br></p><aside    >This doesn't mean it's always the <span>best</span> way to model your problem. If you can also model your problem as, say,  a classification task, that's much simpler, so that's at least a better place to start.<br></aside><p    >The source of examples to learn from in RL is called<strong> the environment</strong>. The thing doing the learning is called <strong>the agent</strong>. The agent finds itself in a <strong>state</strong>, and takes an <strong>action</strong>. In return, the environment tells the agent its new state, and provides a <strong>reward</strong><strong>. </strong>The reward is single number, the higher the better. <br></p><aside    >This is pretty much the same thing as the loss in other abstract tasks. For cultural reasons, reinforcement learning is usually phrased in terms of a value we want to maximize, a reward, and the rest of machine learning is phrased in terms of things we want to minimize, a loss. You could easily translate on into the other, so there's no meaningful difference.<br></aside><p    >The agent chooses its action by a <strong>policy</strong>: a function that maps a state to the action to take in that state. The policy is essentially the model that we learn. As the agent interacts with the world the <strong>learner</strong> adapts the policy in order to maximise the expectation of future rewards.<br></p><p    >In order to translate your problem to the RL abstract task you must decide what your states and actions are, and how to learn the policy.<br></p><p    >The only true constraint that RL places on your problem is that for a given state, the optimal policy may not depend on the states that came before. Only the information in the current state counts. This is known as a <strong>Markov decision process</strong>.<br></p><aside    >In practice this is not a great limitation. If we'd like to use information from one or two states back, we can just extend our definition of what the state of the world is to include what happened in the last two moments. The only thing we really can't do is include information from arbitrarily far back.</aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-004" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-004" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0004anim0.svg" data-images="ReinforcementLearning.key-stage-0004anim0.svg,ReinforcementLearning.key-stage-0004anim1.svg" class="slide-image" />

            <figcaption>
            <p    >Here is a very simple example for a floor cleaning robot. The robot is in a room, which has six positions for the robot to be in, and in one of these, there is a pile of dust. The job of the robot is to find the dust.<br></p><p    >For now, we assume that the position of the dust is fixed, and the only job of the robot is to get to the dust as quickly as possible. Once the robot finds the dust, the world is reset, and the robot and the dust are placed back at the starting position. <br></p><p    >The environment has six states (the six squares). The actions are: up, down, left and right. Moving to any state yields a reward of zero,  except for the G state, in which case it gets a reward of 1.<br></p><p    >It's not very realistic for the world to be this static, but it shows the basic principle of reinforcement learning in the simplest possible setting. The robot doesn't know anything about the world when it starts, except the actions it can take. It has to try these actions, to see what happens.<br></p><aside    >In such a simple example, the robot can ultimately just learn for every state what the best move is, until, after a few trials, it has found the path to the dust, and it has "solved" the environment. In a more realistic example, the starting position and the dust would be randomized, and the robot would perhaps be able to sense the dust from a distance. For now, the simplicity of this example, will allow us to explain the more complex RL methods in detail.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-005" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-005" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0005anim0.svg" data-images="ReinforcementLearning.key-stage-0005anim0.svg,ReinforcementLearning.key-stage-0005anim1.svg" class="slide-image" />

            <figcaption>
            <p    ><strong>Game-playing agents </strong>can also be learned through reinforcement learning. <br></p><p    >In the case of a perfect information, turn-based two player game like tic-tac-toe (or chess or Go), the states are simple board positions. The <strong>available actions</strong> are the moves the player is allowed to make. After an action is chosen, <strong>the environment chooses the opponent’s move</strong>, and returns the resulting state to the agent. All states come with reward 0, except the states where the game is won by the agent (reward=1) or the game is lost (reward=-1). A draw also yields reward 0.<br></p><p    >Note that the environment <strong>doesn't give us intermediate rewards for good moves</strong>. The reward is always zero until the game comes to an end, and there is a winner. Only then do we learn whether the moves we made to get there have been any good at all.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-006" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-006" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0006anim0.svg" data-images="ReinforcementLearning.key-stage-0006anim0.svg,ReinforcementLearning.key-stage-0006anim1.svg,ReinforcementLearning.key-stage-0006anim2.svg" class="slide-image" />

            <figcaption>
            <p    >We can also use reinforcement learning to train an agent to control a physical vehicle. Here is the <strong>cart pole challenge</strong>, also known as the <strong>inverted pendulum</strong>: this is a bit like balancing a broomstick on your hand, except that your hand is replaced by a small robotic cart that moves left and right, and is connected to a pole by a hinge. The aim is to keep the pole from falling over: when the pole starts to lilt right, the cart should move right quickly to compensate, and vice versa.<br></p><p    >The agent controls the cart by moving it left or right. The state it is given is the angle of the pole. The reward is -1 if the pole is vertical. In that case, the agent has "lost" the game. Otherwise the reward is 0. Like the previous example, we don't find out how good our intermediate actions are. Only when we lose the game do we learn that we must have made a mistake somewhere. <br></p><p    >Note also that this is a game we can <strong>only lose</strong>. There is only one nonzero reward and it's negative. The best the agent can do is to put off getting that negative reward as long as possible.<br></p><p    >In physical control settings like these, the cycle between the environment and and the agent needs to be very short, updating at least several times per second.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-007">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-007" title="Link to this slide.">link here</a>
            <iframe
                src="https://www.youtube.com/embed/VCdxqn0fcnE"
                title="YouTube video player"
                frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowfullscreen>
            </iframe>

            <figcaption>
            <p    >Here is another example with a fast rate of actions: <strong>controlling a helicopter</strong>. The helicopter is fitted with a variety of sensors, telling it which way up it is, how high it is, its speed and so on. The combined values for all these sensors at a given moment form the state. The actions following this state are the possible speeds of the main and tail rotor. The rewards, at least in theory, are zero unless the helicopter crashes, in which case it gets a negative reward. <br></p><p    >In practice, it would take too long to train a helicopter entirely "from scratch" like that, and it would be difficult to teach it specific tricks. In this case the helicopter was mostly trained to copy the behaviors of human pilots executing various manoeuvres.<br></p><p    ><br></p><p    >video source: <a href="https://www.youtube.com/watch?v=VCdxqn0fcnE"><strong>https://www.youtube.com/watch?v=VCdxqn0fcnE</strong></a><br>paper: <a href="http://www.robotics.stanford.edu/~ang/papers/ijrr10-HelicopterAerobatics.pdf"><strong>Autonomous Helicopter Aerobatics through Apprenticeship Learning</strong></a>, Pieter Abbeel, Adam Coates,  and Andrew Y. Ng, 2010<br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-008">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-008" title="Link to this slide.">link here</a>
            <iframe
                src="https://www.youtube.com/embed/V1eYniJ0Rnk"
                title="YouTube video player"
                frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowfullscreen>
            </iframe>

            <figcaption>
            <p    >One benefit of RL is that a single system can be developed for many different tasks, so long as the interface between the world and the learner stays the same. Here is a famous experiment by DeepMind, the company behind AlphaGo. The environment is an Atari simulator. The state is a single image, containing everything that can be seen on the screen. The actions are the four possible movements of the joystick and the pressing of the fire button. The reward is determined by the score shown on the screen.<br></p><p    >This means that one architecture can be used to learn different games, without changing anything in between to fit the architecture to the details of the next game. For several of the games, the system learned play the game better than the top human performance.<br></p><aside    ><br></aside><p    >source: <a href="https://www.youtube.com/watch?v=V1eYniJ0Rnk">https://www.youtube.com/watch?v=V1eYniJ0Rnk</a><br></p><p    ><br></p><p    ><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-009">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-009" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0010.png" class="slide-image" />

            <figcaption>
            <p    >Here are some extensions to reinforcement lear ning that we won’t go into (too much) today. <br></p><p    ><br></p><p    >Sometimes the state transitions are<strong> probabilistic</strong>. Consider the example of controlling a robot: the agent might tell its left wheel to spin 5 mm, but on a slippery floor the resulting movement may be anything from 0 to 5 mm.<br></p><p    ><br></p><p    >Another thing you may want to model is <strong>partially observable states</strong>. For example, in a poker game, there may be five cards on the table, but three of them might be face down. We will consider this out of scope, but a lot of the methods used here can be applied blindly relatively well. <br></p><p    ><br></p><aside    >That is, if you have a partially observable state, and a deep reinforcement learning algorithm, you can just feed the observed part to your policy network, and train it the same way as you would for a fully observed problem. <br></aside><p    ><br></p><aside    >image source: <a href="http://www.dwaynebaraka.com/blog/2013/10/03/why-most-csr-budgets-are-wasted/"><span>http://www.dwaynebaraka.com/blog/2013/10/03/why-most-csr-budgets-are-wasted/</span></a><br></aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-010">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-010" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0011.svg" class="slide-image" />

            <figcaption>
            <p    >Because this is Deep Learning, we will assume that the policy is a neural network.<br></p><aside    >It doesn’t need to be, and there are many flavors of reinforcment learning that don’t use neural networks, but most of the breakthroughs in recent years have come from using deep neural networks as policies. <br></aside><p    >The job of an agent is to map states to actions, or states to a <em>distribution</em> over actions. Since this function is called the policy in reinforcement learning, we call the network we will learn that implements this function a <strong>policy network</strong>.<br></p><p    >Here's an example for the cart pole challenge. We represent the state by two numbers (the position of the cart and the angle of the pole) and we use a softmax output layer to produce a probability distribution over the two possible actions. In the picture we just use a simple two-layer MLP, but this could of course be a network with any architecture.<br></p><p    >If we somehow figure out the right weights, this is all we need to solve the problem: for every state, we simply feed it through the network and either choose the action with the highest probability, or sample from the outputs.<br></p><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-011">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-011" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0012.svg" class="slide-image" />

            <figcaption>
            <p    >Here's what a policy network for the Atari problem might look like. <br></p><aside    >In this research something slightly different, called a Q network, was used, but a policy network for the problem would look the same at this level of abstraction.<br></aside><p    >We see that the input consists simply of the raw pixels from the screen. The intermediate layers are a series of convolutions, ReLU activated, followed by a series of fully connected layers. The output layer has a node for every possible action. This this includes moving the joystick and pressing the fire button, the combinations of moving the joystick and pressing the button also get separate nodes. The actions of doing nothing also gets an output node.<br></p><p    >In a policy network, we would apply a softmax activation to the output layer, giving us a categorical distribution over these 18 possible actions<br></p><p    >Once we have our policy network designed. All we need is a way to figure out the correct weights.<br></p><p    >source: Human-level control through deep reinforcement learning, V Minh et al, Nature 2015</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-012">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-012" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0013.svg" class="slide-image" />

            <figcaption>
            <p    >Before we look at some specific algorithms for training the weights of a policy network, we'll sketch out how such training usually proceeds and why it's such a difficult problem compared to the learning we've been doing so far.<br></p><p    >Even though reinforcement learning agents can theoretically learn in an online mode, where they continuously update their model while they explore the world, this can be a very difficult setting to control, and it may lead to very unpredictable behaviors. In practice this is rarely how agents are trained.<br></p><p    >A more common setting is that of <strong>episodic learning</strong>. We define a particular activity that we’d like the robot to learn, and call that an <strong>episode</strong>. This could be one game of chess, one helicopter flight of a fixed length, or one Atari game for as long as the agent can manage to stay alive.<br></p><p    >We then let the agent act one episode, based on its current policy. We observe the <strong>total reward</strong> at the end of the policy, use that to update the parameters of the policy (to learn) and then start another episode.<br></p><p    >Often after training like this for a while, when we are convinced we have a good policy, we keep it fixed when we roll it out to production. That is, when you buy a robot vacuum cleaner, it may contain a policy trained by reinforcement learning, but it almost certainly won’t update its weights as it’s vacuuming your floors. <br></p><aside    >This means that even though the framework of reinforcement learning is fully online in theory, allowing agents to update themselves as they explore the world and the consequences of their actions, in practice this is too poorly controlled to work in productions settings, and we still end up, in some sense, taking our training offline.<br></aside><p    >We will assume episodic learning for the rest of the lecture and consider true online reinforcement learning out of scope.<br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-013">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-013" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0014.svg" class="slide-image" />

            <figcaption>
            <p    >So what’s the big problem? We know how to find good weights for a neural network already: we use minibatch gradient descent and use backpropagation to work out the gradient.<br></p><p    >There are four problems that make it difficult to apply gradient descent as we know it to reinforcement learning problems.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-014">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-014" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0015.svg" class="slide-image" />

            <figcaption>
            <p    >The problem of <strong>sparse rewards</strong> (or sometimes sparse loss) is the issue that very few states have a meaningful reward. This is not always the case, but it is very common.<br></p><p    >In a chess game, there are three states with meaningful loss: lost, won or  a draw. All other states, while the game is still in progress, provide no meaningful reward. We could of course <em>estimate</em> the value of these states to help our model learn (more about that later), but we might estimate these values wrong. If we can learn purely from the sparse reward signal (the rewards that  we <em>know</em> to be correct), we can be sure that we’re not inadvertently sending the model in the wrong direction.<br></p><p    >Sparse loss is an especially critical problem at the start of training. When a policy network for playing chess is initialized with random weights, it will simply make random moves. Somehow, it needs to reason all the way backward from a losing position to the starting moves of a chess match to figure out which starting moves reduce the likelihood of losing.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-015">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-015" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0017.svg" class="slide-image" />

            <figcaption>
            <p    >The problem of <strong>delayed reward</strong> is that we have to decide on our immediate <em>action</em>, but we don’t get immediate<em> feedback</em>. <br></p><p    >In the cart pole task, when the pole falls over, it may be because we made a mistake 20 timesteps ago, but we only get the negative reward when the pole finally hits the ground. Once the pole started tipping over to the right, we may have moved right twenty times: these were good actions, which should be rewarded, but they were just too late to save the situation.<br></p><p    >Another example is crashing a car. If we’re learning to drive, this is a bad outcome that should carry a negative reward. However most people brake just before they crash. These are good actions that simply failed to prevent a bad outcome. We shouldn’t learn not to brake before a crash, we should work backward to where we went wrong (like taking a turn at too high a speed) and apply the negative feedback to only those actions.<br></p><p    >This is also called the<strong> credit assignment problem</strong>, and in many ways, it’s what reinforcement learning is all about. <br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-016">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-016" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0018.svg" class="slide-image" />

            <figcaption>
            <p    >If we draw a run of our policy like this, we are essentially unrolling the execution of the network over time, much like we did with the recurrent neural nets. If we could apply backpropagation through time, we could let the backpropagation algorithm deal with credit assignment for us. We take the reward at each point, and backpropagate it through the run to compute the gradients over the weights.<br></p><p    >Here unfortunately, a lot of parts of the model <strong>aren’t differentiable</strong>, chief among them <strong>the environment</strong>. Even if the environment were a differentiable function (which it usually isn't) we are not supposed to know exactly how it works. The whole point of reinforcement learning is that we have to <strong>learn </strong>how the environment works through exploration. So here, the trick of unrolling time and using backpropagation doesn't work for us.<br></p><p    >Of course, if we could solve the problem of non-differentiable loss, we could update our weights in a much more <em>directed</em> fashion.  We could follow the gradient of the reward rather than take random steps in model space. While we can't make the loss differentiable directly, what we can do is <strong>estimate</strong> what backpropagation would do if the loss were differentiable. </p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-017" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-017" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0019anim0.svg" data-images="ReinforcementLearning.key-stage-0019anim0.svg,ReinforcementLearning.key-stage-0019anim1.svg" class="slide-image" />

            <figcaption>
            <p    >The final problem in RL is the <strong>exploration vs. exploitation </strong>tradeoff. <br></p><p    >In this scenario drawn here the squares are states, and the agent moves from state to state to find a reward. Each time the agent finds a reward it is reset to the start state. This is like the floor cleaning robot example.<br></p><p    >An agent stumbling around randomly will most likely find the<span> +1 reward</span> first.  After a few resets it will have figured out how to return to the +1 reward. If it exploits only the things it has learned so far, it will keep coming back for the +1 reward, never reaching the <span>+100 reward </span>at the end of the long tunnel. An agent that follows a more random policy, that sometimes moves away from known rewards will <strong>explore </strong>more and eventually find the bigger treasure. At first, however, the exploring agent does markedly worse than the exploiting agent.<br></p><p    >This is the exploration/exploitation trade-off. The more we exploit what we've learned so far, the higher the rewards in the immediate future. However, if we deviate from what we know, and explore a little more, the reduction in immediate reward may be offset by the increased reward we get in the far future from understanding the environment better. <br></p><aside    >If you look for it, you'll see the exploration/exploitation tradeoff crop up everywhere. Not just in reinforcement learning, but also in other AI problems and in general planning and strategy problems. For instance, if you set up a software company. Perhaps your software is perfect for one group of users. If you do your best to sell to them, you will always have great success, but the amount of customers remains limited. If you try a different group of users, you may not do so well, but it does allow you to learn what these new users are missing in your software. If you make the investment to talk to a new userbase, it will lead to lower profits in the short term, but a broader userbase in the long term.<br></aside><aside    >Or imagine a soccer team that always plays in a 4-3-3 formation. They play this so often that they are very good at it. However, it also makes them exploitable, since the opponents know what to expect. If they start playing alternative set ups like 3-4-3, they will start losing in the immediate future, because they are unused to playing like this. In the long term, however, they will learn this new style of play, and the added variety in their playbook will make them less exploitable by opponents.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-018">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-018" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0020.svg" class="slide-image" />

            <figcaption>
            <p    >So, these are the four main problems that RL algorithms must deal with.<br></p><p    >If your problem has any of these properties, it can pay to tackle it in a reinforcement learning setting, even if the problem as a whole doesn’t look like a reinforcement learning task to begin with. <br></p><p    >For instance, a network architecture with a non-differentiable sampling step in the middle could be trained using reinforcement learning methods, even if the task doesn’t really have “actions” or an “environment”.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-019" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-019" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0021anim0.svg" data-images="ReinforcementLearning.key-stage-0021anim0.svg,ReinforcementLearning.key-stage-0021anim1.svg" class="slide-image" />

            <figcaption>
            <p    >This is the notation we will use. Note that the policy is a <em>probability distribution</em> over the possible actions at time t. In our case, the policy is always a neural network, usually with a softmaxed final layer ove the actions, which gives us a probability distribution. <br></p><aside    >Reinforcement learning allows methods that pick a single action, but probabilistic policies like these work much better with gradient based learning, which requires arbitrarily small changes to behavior. <br></aside><p    >In addition, we also need to talk about trajectories. A trajectory is essentially a single episode sampled from the policy and the environment. <br></p><p    >It’s best to think of these as random variables. <br></p><aside    >We may at times be a bit sloppy and use, for example, <span>a</span><sub>t</sub> both for the actual action chosen and for the random variable representing the chosen variable. Hopefully it will be clear from context. <br></aside><p    >The environment is specified by two functions: the transition function, which gets us from the current state and action taken to the next state, and the reward function, which tells us how much to reward the agent for taking action <span>a</span><sub>t</sub> in state <span>s</span><sub>t</sub>. </p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-020">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-020" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0022.svg" class="slide-image" />

            <figcaption>
            <p    >Most reinforcement learning makes one crucial, simplifying assumption on the environment and reward: that it has a one-step “memory”. Specifically, that what the environment gives you back, the next state and reward, only depends on what you just saw (the last state) and what you just did (the last action).<br></p><p    >Consider a chess game: the Markov assumption states that your opponent (which is part of the environment) will make his next move based on what the board looks like, and not how you got there. It doesn’t matter whether you made a mistake, and then recovered, or played flawlessly, the current state of the board is all that matters for how the opponent makes their choice. This may not be true in all human chess games, but it’s a useful assumption for computer chess.<br></p><aside    >This is even stronger than the Markov assumption in the slide, we don’t even care about the last action, just the last state. <br></aside><p    >The main consequence of the Markov property is that our model also need not care about the history: it can choose the optimal action (or one of them if there are several equally good ones) from just the current state. <br></p><aside    >For this to hold you need to make sure that the number of steps left in the episode is part of the state (or the episode is infinite), the state and action spaces are finite, and the state is fully observable.<br></aside><p    >A reinforcement task, or <em>decision process</em>, that satisfies the Markov assumption is called a<em> Markov decision process</em>, or <em>MDP</em>.<br></p><p    >For many problems the Markov assumption may seem too strong. For example, in a card game, you may want to look back what people did a few moves ago. This can be fixed so long as you never want to look more than a finite number of steps back. If you want to look k steps back, you just add the last k steps of history to your state. This makes the state much more complex, blowing up your state space, so it isn’t free, but after you do this, your decision process is Markovian. <br></p><aside    >One example is a properly implemented chess:  a few niche moves, like capturing en passant and castling are dependent on things that can happen at any time in the game. For example if you’ve moved your rook you cannot castle on that side anymore. To make chess a Markov decision process, the state should capture whether you’ve moved your rook. So, a “picture of the board” isn’t quite a complete state for an MDP, but if you add whether castling is still allowed, together with some other information, it becomes an MDP. </aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-021">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-021" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0023.svg" class="slide-image" />

            <figcaption>
            <p    >Markov decision processes model the RL loop.  An MDP is defined as a distribution over trajectories: What trajectories are most likely, given that our agent acts in the environment according to the policy π<sub>θ</sub>?<br></p><p    >An MDP defines the probability of a trajectory <strong>τ</strong>, when interacting using policy π<sub>θ</sub>. This probability is computed as shown in the slide. It combines the probability that the policy gives us over actions, with the probability that the environment gives us over state transitions.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-022" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-022" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0024anim0.svg" data-images="ReinforcementLearning.key-stage-0024anim0.svg,ReinforcementLearning.key-stage-0024anim1.svg" class="slide-image" />

            <figcaption>
            <p    >In this lecture, we will draw the computation of reinforcement learning trajectories as computation graphs. This will help us to figure  out how to translate the episode rollouts that we get from reinforcement learning to the ma chine we’ve developed for deep learning. As a recap: a computation graph is a bipartite graph with value nodes and computation nodes, indicated as shown in the slide. <br></p><p    >In addition to this, we will put a tilde in the computation node is sampling is involved (which often complicates backpropagation) and we will use dotted lines for paths over which we cannot differentiate. In the current context that usually means that these paths are computed by the environment, so we are not allowed to see what computations are being performed there. </p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-023" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-023" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0025anim0.svg" data-images="ReinforcementLearning.key-stage-0025anim0.svg,ReinforcementLearning.key-stage-0025anim1.svg,ReinforcementLearning.key-stage-0025anim2.svg,ReinforcementLearning.key-stage-0025anim3.svg,ReinforcementLearning.key-stage-0025anim4.svg,ReinforcementLearning.key-stage-0025anim5.svg,ReinforcementLearning.key-stage-0025anim6.svg,ReinforcementLearning.key-stage-0025anim7.svg" class="slide-image" />

            <figcaption>
            <p    >MDPs can be illustrated using a variant of computation graphs. These represent the dependencies between how the different components of the MDP are generated step by step. This is done by following the lines in the graph. Dotted lines denote non-differentiable computation. A node with the tilde (~) operation is a sampling step. <br></p><p    >First, we generate the initial state s0. <br></p><aside    >In the simplest MDP, this is a constant value, like the opening board state of chess. If the state is randomly chosen, the value node can be replace with a sampling node.<br></aside><p    >This is not conditioned on any input, which is represented by the fact that there are no incoming arrows. Next, we pass the generated initial state through the policy network <span>π</span><sub>θ</sub> to get a probability distribution over possible actions. From this distribution, we generate the first action <span>a</span><sub>0</sub>. <br></p><p    >Following the arrows, we pass the initial state <span>s</span><sub>0</sub> and the first action <span>a</span><sub>0</sub> to the environment and generate the next state <span>s</span><sub>1</sub> and the associated reward <span>r</span><sub>1</sub> of this state. <br></p><p    >The process repeats from this point: generate an action from the policy, and use it together with the state to generate the next state and reward.<br></p><aside    >Note that the<span> policy</span> doesn’t observe the <span>reward</span>. The learning algorithm does (the complete computation graph will sum up all the rewards into a single episode reward) but the policy usually doesn’t see it. This allows us to run the policy in settings where we cannot compute a reward, which is usually what we ultimately want to do. </aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-024" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-024" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0026anim0.svg" data-images="ReinforcementLearning.key-stage-0026anim0.svg,ReinforcementLearning.key-stage-0026anim1.svg" class="slide-image" />

            <figcaption>
            <p    >The <span>total reward</span> is simply the sum of all rewards the agent receives during one trajectory. <br></p><aside    >Note that a sum of random variables is also a random variable, so you can read the total reward as a random variable, if you treat the individual rewards as random variables.<br></aside><p    >We will often deal with <em>discounted</em> rewards. These encode that we prefer our rewards sooner than later, and is encoded using the discount factor \gamma. Usually, this is a number very close to 1, like 0.999. Using the discount factor, rewards decay exponentially, such that rewards very far in the future are weighted infinitely low. Another benefit of the discount factor is that we can deal (at least in theory) with episodes that are infinitely long. So long as the reward is bounded, the total discounted reward of an an infinitely long episode will still be bounded. <br></p><aside    >The undiscounted reward is just the disacounted reward with <span>γ</span> = 1, so we can develop our notation with the discounted reward, and cover both options.<br></aside><p    >Of course the discounted reward over a randomly sampled trajectory is just one sample. What we are actually interested in optimizing is the value over all samples: the expected value. This we call J. It’s a bit like the loss we had so far, except we want to maximize it. <br></p><aside    >This is  just a historical artifact. RL researchers could just as easily have defined MDPs in terms of loss rather than reward, and indeed when you implement all of this in pytorch you will just convert to a loss by sticking a - in front of  J. Nevertheless, the idea of a reward is so ingrained in RL methods, that seems inappropriate to use loss as the objective function. <br></aside><p    >The expected reward is a lot like the expected loss we talked about in the “Tools of the Trade” lecture: it’s not something we can compute, and we will estimate it by sampling trajectories, but it pays to start from an uncomputable quantity that we would like to maximize, and then to simplify to something we can actually compute. </p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>



        <section class="video" id="video-024">
            <a class="slide-link" href="https://dlvu.github.io/rl#video-24">link here</a>
               <iframe
                    src="https://www.youtube.com/embed/tbV2udJmssM"
                    title="YouTube video player"
                    frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowfullscreen>
               </iframe>
        </section>


       <section id="slide-025">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-025" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0027.svg" class="slide-image" />

            <figcaption>
            <p    >In this video, we’ll look at two simple methods for training a policy network: random search and policy gradients.<br></p><p    ><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-026" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-026" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0028anim0.svg" data-images="ReinforcementLearning.key-stage-0028anim0.svg,ReinforcementLearning.key-stage-0028anim1.svg" class="slide-image" />

            <figcaption>
            <p    >So, now that we understand the abstract task of reinforcement learning and what makes it difficult, how do we solve it? <br></p><p    >We'll assume that the policy takes the form of some neural network. We'll need to think a little bit about how to represent the state and the actions as tensors, but we won't focus much on the internals of the neural network. They could be fully connected layers, recurrent layers, convolutions, etc. The methods we develop here will work regardless of the internals.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-027" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-027" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0029anim0.svg" data-images="ReinforcementLearning.key-stage-0029anim0.svg,ReinforcementLearning.key-stage-0029anim1.svg,ReinforcementLearning.key-stage-0029anim2.png" class="slide-image" />

            <figcaption>
            <p    >As an example, let’s look at how we might learn to play tic-tac-toe by framing it as a reinforcement learning problem and solving it with random search.<br></p><p    > We’ll return to this example for every reinforcement learning algorithm we introduce.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-028" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-028" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0030anim0.svg" data-images="ReinforcementLearning.key-stage-0030anim0.svg,ReinforcementLearning.key-stage-0030anim1.svg,ReinforcementLearning.key-stage-0030anim2.svg" class="slide-image" />

            <figcaption>
            <p    >The first thing we need to decide on is what the environment will be. To keep things simple, we’ll assume that we have some fixed opponent that we are going to try to beat. This could be some algorithmic player we’ve built based on simple rules. If we don’t have any such algorithm available, we could just start with an opponent that plays random moves, train a policy network that beats that player, and then iterate: we make our trained network the new opponent and train a new network to beat it. <br></p><aside    >In practice, it’s a good idea to maintain a<span> pool of opponents</span> and sample one at random for each episode, so that the network doesn’t overfit to beating one opponent, but maintains a good general strategy. Once we've converged to a good model, we just add the current model to the pool, and continue training.<br></aside><p    > The episodes are simple games against the opponent. The state is simply the game board at any given moment, and an action is placing our symbol in one of the squares. <br></p><p    >We model our policy by a neural network, a policy network. We represent the board as a 3x3 matrix, containing 0s for empty squares, -1s for squares occupied by the opponent, and 1s for squares we occupy. We can flatten this matrix into a vector and feed it to a fully connected network, or keep it a 2 tensor and feed it to a convolutional neural net. The output layer of the network also contains 9 units that represent the squares of the board. We softmax the output layer and interpret the resulting probabilities as a probabilistic policy: the probability on the first output node is the probability that we’ll place a cross in the top left corner square.<br></p><p    >We then play a game by taking our current policy network, and <strong>sampling from the output distribution</strong> over the possible actions. We could also choose the action with the highest probability, but remember that at the start of learning, these probability ar completely arbitrary. If we assign a low probability to a good action, we should take that action occasionally to learn that the probability should actually be higher.<br></p><aside    >We needn’t worry about forcing the neural network not to make illegal moves, like placing a cross where there already was a symbol. If we simply set the rules so that an illegal move always results in instant loss of the game, then it’s likely that the neural network learns not to place crosses in those squares. In short, we don’t hardcode the rules, we let the network <strong>learn </strong>the rules.<br></aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-029" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-029" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0031anim0.svg" data-images="ReinforcementLearning.key-stage-0031anim0.svg,ReinforcementLearning.key-stage-0031anim1.svg,ReinforcementLearning.key-stage-0031anim2.svg,ReinforcementLearning.key-stage-0031anim3.svg" class="slide-image" />

            <figcaption>
            <p    >Training this model by random search is very simple. We gather up all the weights of the policy network into a vector <strong>p</strong> and call that our current model. We run a few episodes, that is games against the opponent, and we see how many it wins. More precisely, what its average reward is over all the episodes. We then apply a small perturbation to <strong>p</strong>, like some random noise, and call the resulting policy<span> </span><strong>p</strong><strong>’</strong>. We check the average reward for <strong>p’</strong>, and if it’s higher that that for<strong> </strong><strong>p</strong>, we call <strong>p’</strong> the new current model. <br></p><p    >If it isn’t higher, we discard <strong>p’</strong> and keep <strong>p</strong> as the current model.<br></p><p    >We iterate for as long as we have patience and see if the resulting model is any good.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-030">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-030" title="Link to this slide.">link here</a>
            <iframe
                src="https://www.youtube.com/embed/CGHgENV1hII"
                title="YouTube video player"
                frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowfullscreen>
            </iframe>

            <figcaption>
            <p    >This is an exceedingly simple method, but for some games, like the Atari game Frostbite, it already works very well. <br></p><aside    >Remember that the Atari challenge is "from pixels." You're looking at a substantial convolutional neural network trained entirely by random search. No calculus required.<br></aside><p    >video source: <a href="https://www.youtube.com/watch?v=CGHgENV1hII"><strong>https://www.youtube.com/watch?v=CGHgENV1hII</strong></a><br></p><p    ></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-031">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-031" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0033.svg" class="slide-image" />

            <figcaption>
            <p    >Random search functions as an extremely simple baseline. In theory, you now have everything you need to solve a complex reinforcement learning problem. In practice, this method is very sensitive to the hyperparameters you use, and it can be very complex to train a neural net to do something at simple as just making legal moves in tic-tac-toe.<br></p><p    >To make the method a little more powerful, we can apply all the tricks we used in the second lecture: we can use simulated annealing, branching random search or even population methods.<br></p><p    >The downside of the method is that since it's relatively stupid, it may take a long time to learn anything. We already know a lot about how to "open up" the black box and use the information about how our model is composed, to come up with a good direction in model space to move. If we can work some of those methods into the reinforcement learning setting, we can expect to learn more efficiently.<br></p><p    >A final downside, which plagues many reinforcement learning problems is that of variance. If model <strong>p</strong> wins 8 out of 200 games, and model <strong>p'</strong> wind 13 out of 200 games, can we really be sure that <strong>p'</strong> is the better model? There is some randomness in these games, so it's very possible that<strong> p'</strong> just got lucky, and both models perform the same or even worse,<span> </span><strong>p'</strong> actually performs better. Since we are only making very small perturbations, we end up with very small differences in our models, so the differences in performance will be very small too. Even a little bit of variance is enough to entirely eclipse such a small difference.<br></p><p    >In the long run, we still end up with a movement in model space that is more likely to be pulled towards well performing models, but the higher the variance, the weaker this effect, and the longer wee need to train.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-032">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-032" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0034.svg" class="slide-image" />

            <figcaption>
            <p    >Let's look at a method that uses a little more information about what our model actually looks like and what its doing. The method of <strong>policy gradients</strong>.<br></p><p    >In the last video, we noted two things: <br></p><p     class="list-item">We can<strong> unroll </strong>the computation of an episode in our learning process.<br></p><p     class="list-item">We cannot backpropagate through this unrolled computation graph, because parts of it are <strong>not differentiable</strong>. Specifically the sampling of actions from the output of the neural net is not differentiable, and the computation of the environment is not even accessible to us: it’s essentially a secret that we are meant to discover by learning.</p><p     class="list-item"></p>
            </figcaption>
       </section>





       <section id="slide-033">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-033" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0035.svg" class="slide-image" />

            <figcaption>
            <p    >Here’s the same picture in more detail, on our computation graph. Ideally, we’d backpropagate directly all the way from the total reward node at the top down to the parameter node at the bottom to compute our gradient. Then we could simply perform gradient <em>ascent</em> (since we’re maximizing) to improve our policy. <br></p><p    >This creates three issues:<br></p><p    >- We can’t actually see the blue parts of the computation graph (or if we can, we shouldn’t be looking at them by the rules of RL).<br></p><p    >- The action are sampled, which is a computation that  we usually cannot backprop through<br></p><p    >- We don’t actually want to optimize a randomly sampled <span>R</span>, we want to optimize the <em>expected</em> <span>R</span>. <br></p><aside    >Of course, randomly sampling an R and then optimizing it, and sampling another R and then optimizing that and so on, may be a good way to optimize for the expected R. It’s what we do in offline learning when we train in batches. However, we’d like to start with the actual goal, the expected R and </aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-034" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-034" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0036anim0.svg" data-images="ReinforcementLearning.key-stage-0036anim0.svg,ReinforcementLearning.key-stage-0036anim1.svg" class="slide-image" />

            <figcaption>
            <p    >We’ll use a trick we’ve used many times before: Monte Carlo estimation. When we have an expectation we’d like to estimate, we simply replace it with the average of a sample. <br></p><p    >The problem is that we don’t have an expectation: we have the gradient of an expectation. We cannot apply Monte Carlo directly. First, we have to rewrite it so that the gradient is on the outside.<br></p><aside    >Note that the expectation is fundamentally a sum, and we are allowed to take the gradient operator inside a sum, so if we’re  careful, we should be able to work this out by simple rewriting.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-035">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-035" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0037.svg" class="slide-image" />

            <figcaption>
            <p    ></p>
            </figcaption>
       </section>





       <section id="slide-036">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-036" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0038.svg" class="slide-image" />

            <figcaption>
            <p    ></p>
            </figcaption>
       </section>





       <section id="slide-037">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-037" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0039.svg" class="slide-image" />

            <figcaption>
            <p    ></p>
            </figcaption>
       </section>





       <section id="slide-038" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-038" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0040anim0.svg" data-images="ReinforcementLearning.key-stage-0040anim0.svg,ReinforcementLearning.key-stage-0040anim1.svg,ReinforcementLearning.key-stage-0040anim2.svg" class="slide-image" />

            <figcaption>
            <p    >To finish up, let’s see what this looks like in our our tic-tac-toe example. </p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-039" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-039" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0041anim0.png" data-images="ReinforcementLearning.key-stage-0041anim0.png,ReinforcementLearning.key-stage-0041anim1.png" class="slide-image" />

            <figcaption>
            <p    >Here's an illustration of a full episode (a sample size K of 1). We end up losing the game, and getting a reward of <span>-1</span>. For simplicity, we use no dis counting, so <span>gamma </span>= 1.<br></p><p    >To estimate our gradient with respect to this reward, we multiply it by the derivative of ln p(<span>a</span>) wrt <span>w</span> for each parameter w in the network.<br></p><p    >Each weight occurs in three different copies of our network. If we add up the gradients we get for each, we compute the inner sum of slide 37. The outer sum is achieved by doing this for a batch of size K, and summing out the loss of a batch<br></p><p    >Note that he given gradient is of the output of the neural network with respect to one of its weights, so the chain rule and backpropagation can do the rest for us.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-040" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-040" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0042anim0.svg" data-images="ReinforcementLearning.key-stage-0042anim0.svg,ReinforcementLearning.key-stage-0042anim1.png" class="slide-image" />

            <figcaption>
            <p    >If we coded everything by hand, we could<br></p><p    >However, if we want to use Pytorch or a similar platform, we’d like to use the existing backpropagation algorithm to do this for us. In such systems we usually need a scalar loss to call backward() on. REINFORCE doesn’t give us such a loss, it gives us our gradient estimate directly.<br></p><p    >Luckily it’s easy to trick Pytorch into computing the correct loss for us: all we need to do is bring the reward back inside the dervative (which we can do because it’s just a constant). Then, using this as the loss, calling loss.backward() will cause the backpropation algorithm to set the gradients to all the required values: the derivative of <span>reward</span> * ln p(a) with respect to each weight.<br></p><p    >Finally, we need to take into account that this is the gradient estimate for the reward, and pytorch will naturally follow the gradient downhill (it assumes a loss not a reward). This is solved by simply multiplying the reward by -1 to make it a loss.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-041" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-041" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0043anim0.png" data-images="ReinforcementLearning.key-stage-0043anim0.png,ReinforcementLearning.key-stage-0043anim1.png" class="slide-image" />

            <figcaption>
            <p    >Here's an illustration of a full episode (a sample size K of 1). We end up losing the game, and getting a reward of <span>-1</span>. For simplicity, we use no dis counting, so <span>gamma </span>= 1.<br></p><p    >To estimate our gradient with respect to this reward, we multiply it by the derivative of ln p(<span>a</span>) wrt <span>w</span> for each parameter w in the network.<br></p><p    >Each weight occurs in three different copies of our network. If we add up the gradients we get for each, we compute the inner sum of slide 37. The outer sum is achieved by doing this for a batch of size K, and summing out the loss of a batch<br></p><p    >Note that he given gradient is of the output of the neural network with respect to one of its weights, so the chain rule and backpropagation can do the rest for us.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-042">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-042" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0044.svg" class="slide-image" />

            <figcaption>
            <p    >Here is some pytorch inspired pseudocode.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-043">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-043" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0045.svg" class="slide-image" />

            <figcaption>
            <aside    >In many deep learning systems, like pytorch, you can't just set a gradient estimate on the output of your neural net and tell the system to backpropagate it. The trick is to set a loss for which our gradient estimate is the local derivative, and then tell the system to backpropagate on that proxy loss. If you do this right, the result is equivalent to the correct gradient estimate.</aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-044">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-044" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0046.svg" class="slide-image" />

            <figcaption>
            <p    >To understand the role of variance, consider the losing move in our example game. If instead we had made the move shown, we would have won. However, at the start of training, model plays highly randomly, and it may only play this move one in five times.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-045" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-045" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0047anim0.svg" data-images="ReinforcementLearning.key-stage-0047anim0.svg,ReinforcementLearning.key-stage-0047anim1.svg" class="slide-image" />

            <figcaption>
            <p    >One problem that REINFORCE is particularly sensitive to is poorly balancer rewards. Here is a very simple example. All de rewards have a common offset of about 1000. <br></p><p    >This means that whatever actions we take our gradients are going to be multiplied by about  1000, which is going to throw off our learning. <br></p><p    >There are two solutions: we retune our learning rate, to negate the effect, or we simply subtract 1000 from all rewards to normalize them. </p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-046">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-046" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0048.svg" class="slide-image" />

            <figcaption>
            <p    >Here is a more subtle version of the same problem. The average reward is now exactly 0, but once we’ve taken the first action, we still have a huge offset on the rewards in our future: either -1000 or 1000. <br></p><p    >Re-tuning the learning rate isn’t going to help, and neither is subtracting some constant from all rewards. What we need to do is subtract a different constant from the reward depending on whether we’re in the upper or lower branch. In other words, we should subtract a value from the reward that depends on the current state. </p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-047">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-047" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0049.svg" class="slide-image" />

            <figcaption>
            <p    ></p>
            </figcaption>
       </section>





       <section id="slide-048">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-048" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0050.svg" class="slide-image" />

            <figcaption>
            <p    >This last baseline hints at a more powerful </p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-049">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-049" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0051.svg" class="slide-image" />

            <figcaption>
            <p    >source: <a href="https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#baselines-in-policy-gradients"><strong>https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#baselines-in-policy-gradients</strong></a><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-050">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-050" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0052.svg" class="slide-image" />

            <figcaption>
            <p    >The figure shows an extreme example, of why this is a problem.<br></p><p    > For the first action, the agent gets a reward of 1000, and for the second action, an additional reward of 1 or 2. The result, under naive reinforce, is that the total reward is dominated by the past actions. The problem is the same as it was before: a large common offset in all the rewards following one state. <br></p><p    >The solution is the same as well, we can simply subtract the past rewards. Or, equivalently optimize only the future rewards. </p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-051">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-051" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0053.svg" class="slide-image" />

            <figcaption>
            <p    ></p>
            </figcaption>
       </section>





       <section id="slide-052">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-052" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0054.svg" class="slide-image" />

            <figcaption>
            <p    >So, which parts of our problem do random search and policy gradients solve? We have a solution to some extent for the sparse loss, credit assignment and non-differentiable, since the we only focus on the total loss over an episode. We may need many episodes for the effects to average out properly, but in principle, this is the start of a solution.<br></p><p    >It’s important to note, however, that we haven’t solved the <strong>exploration vs. exploitation problem</strong>. If we always follow our currently best policy, we are still very likely to be seduced by early successes  and end up just repeating a known formula for a quick and low reward, rather than finding a more complex path towards a higher reward. Put simply, we quickly get stuck in local minima.<br></p><p    >The optimal tradeoff between exploration and exploration is not easy to define, and in some sense, it’s a subjective choice: how much immediate gain are we willing to trade off against long-term gain. Nevertheless, there are simple ways to at least give yourself control over the behavior of your learner.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-053">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-053" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0055.svg" class="slide-image" />

            <figcaption>
            <p    >One trick is <strong>Boltzmann exploration</strong>. Instead of sampling from the normal softmax output, we introduce a new softmax with a <strong>temperature</strong> parameter. The temperature is divided by the elements before they are exponentiated and normalized. <br></p><p    >The higher we set the temperature, the more likely we are to select those actions that we currently think are poor. This may lead to low immediate reward, but it increases the probability of findign routes to new parts of our state space that ultimately lead to higher rewards.<br></p><p    >We can set a fixed temperature, or schedule the temperature to start high, and decrease towards the end of our training run, so that we start by exploring, and end up optimizing for the part of the state space we've observed.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-054">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-054" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0056.svg" class="slide-image" />

            <figcaption>
            <p    >Another approach is epsilon greedy sampling. Here, we never sample from the probability distribution given by the policy. Instead, we just always pick the highest-probability actions. Except, with some small probability we pick a totally random action.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-055">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-055" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0057.svg" class="slide-image" />

            <figcaption>
            <p    >Policy gradients allow us to use a little more information about our model architecture, but it's still treating the environment as little more than a black box. We are saying very little about what it would mean to solve a reinforcement learning  problem, or what we're actually learning about the state space, how we're navigating the state space, and so on.<br></p><p    >In the next video, we'll look at Q-Learning: an algorithm that is a little more complex, but that more explicitly explores the state space.</p><p    ></p>
            </figcaption>
       </section>



        <section class="video" id="video-055">
            <a class="slide-link" href="https://dlvu.github.io/rl#video-55">link here</a>
               <iframe
                    src="https://www.youtube.com/embed/xf_MHXxzf1Y"
                    title="YouTube video player"
                    frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowfullscreen>
               </iframe>
        </section>


       <section id="slide-056">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-056" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0058.svg" class="slide-image" />

            <figcaption>
            <p    ><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-057" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-057" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0059anim0.svg" data-images="ReinforcementLearning.key-stage-0059anim0.svg,ReinforcementLearning.key-stage-0059anim1.svg,ReinforcementLearning.key-stage-0059anim2.svg" class="slide-image" />

            <figcaption>
            <p    >Since we're digging a little more into the specifics of reinforcement learning, we'll start by setting up some more formal notation for the various elements of the abstract task.<br></p><p    >The reward function r(<span>s</span>, <span>a</span>) determines the reward that the environment gives for taking a particular action in a particular state (only the <em>immediate</em> reward). The state transition d(<span>s</span>, <span>a</span>) function tells us how the environment decides what state we end up in after taking some action. d(<span>s</span>, <span>a</span>) = <span>s'</span> means that if we're in state <span>s</span> and we take action <span>a</span>, we will end up in state <span>s'</span>.<br></p><aside    >This assumes that the environment is entirely deterministic. When we move to deep q-learning , we will see that we can use probabilistic environments without changing our method, but for now we will stick with this assumption.<br></aside><p    >In most cases, the agent will not have access to the reward function or the transition function and it will have to take actions to observe them. <br></p><p    >Sometimes, the agent will learn a deterministic policy, where every state is always followed by the same action. In other cases it’s better to learn a<strong> probabilistic policy </strong>where all actions are possible, but certain ones have a higher probability. For now, we will assume that we are learning a <strong>deterministic policy</strong>.<br></p><aside    >For policy gradients the probabilistic policy is a requirement. Q-Learning works with both approaches.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-058" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-058" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0060anim0.png" data-images="ReinforcementLearning.key-stage-0060anim0.png,ReinforcementLearning.key-stage-0060anim1.png" class="slide-image" />

            <figcaption>
            <p    >While policy gradient descent is a nice trick, it doesn’t really get to the heart of reinforcement learning. To understand the problem better let’s look at Q-learning, which is what was used in the Atari challenge.<br></p><p    >The example we’ll use is the robotic hoover, also used in the first lecture. We will make the problem so simple that we can write out the policy explicitly: the room will have two states, the hoover can move left or right, and one of the states has dust in it. Once the hoover finds the dust, we reset. (The robot is reset to state A, and the dust is replaced, but the robot keeps its learned experience).<br></p><p    >If we just write down in a table what action we will take in every single state, we can specify a full policy. By directly learning all the values in such a table, we can actually <em>solve</em> a simple reinforcement learning problem: define and then find the optimal solution. This kind of analysis is often called<strong> tabular reinforcement learning</strong>. <br></p><aside    >Tabular RL can be used in practice, if the problem isn't too complex. However, it's not usually a good approach, because it doesn't generalize between states. If two states are very similar, for instance two tic-tac-toe positions that are rotations of one another, a good model should recognize that the best action to take should also be similar.  In tabular learning similarities between states are not taken into account. Once we replace the tabular policy with a neural network, we will get the best of both worlds. For now, we'll assume that we have a tabular policy.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-059">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-059" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0061.svg" class="slide-image" />

            <figcaption>
            <p    >If we fix our policy to some table matching states to actions, then we know for a given policy what all the future states are going to be, and what rewards we are going to get. The discounted reward is the value we will try to optimise for: we want to find the policy that gives us the greatest discounted reward for all states. Note that this can be an infinite sum.<br></p><aside    >We can only do this if we have access to the transition function and the reward function, so the agent can't compute this value, but we can at least define it as a value that exist, and that we can try to estimate. Note also that we are limiting ourselves here to deterministic policies: for a fixed policy we always do the same thing in the same state.<br></aside><p    >If our problem is finished after a certain state is reached (like a game of tic-tac-toe) the discounted reward has a finite number of terms. If the problem can (potentially) go on forever (like the cart pole) the sum has an infinite number of terms. In that case the discounting ensures that the sum still converges to a finite value.<br></p><aside    >You can think of <span>γ</span> as a hyperparameter. We can set it to different values to get slightly different "optimal" behaviors.</aside><aside    ></aside>
            </figcaption>
       </section>





       <section id="slide-060" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-060" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0062anim0.svg" data-images="ReinforcementLearning.key-stage-0062anim0.svg,ReinforcementLearning.key-stage-0062anim1.svg" class="slide-image" />

            <figcaption>
            <p    >The discounted reward we get from state s for a given policy π is called V<sup>π</sup>(s0), the <strong>value function </strong>for the policy π. This represents the <strong>value</strong> of state s: how much we like to be in state <span>s</span>, given that we stick to policy π. If we get a high reward in the future when we start in state <span>s</span>, then state <span>s</span> has a high value for us.<br></p><p    >Using the value function, we can define our <strong>optimal policy</strong>, π*. This the policy that gives us the highest value function for all states. <br></p><aside    >You may wonder whether this is always a <span>single </span>policy. What if policy A gives us the highest reward from state s, and policy B gives us the highest reward from state <span>q</span>? The answer is that we can simply define a new policy C that follows a if we're in <span>s</span> and B if we're in <span>q</span>.<br></aside><p    >Once we've defined the optimal policy π*, we can define the value function V*(s), which is just the value function for the optimal policy. <br></p><p    >In some sense, V* gives us the <em>objective </em>value of a state. This is the reward we could get out of the state if we were smart enough to follow the optimal policy. If we can't it's our own fault for having a suboptimal policy.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-061" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-061" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0063anim0.svg" data-images="ReinforcementLearning.key-stage-0063anim0.svg,ReinforcementLearning.key-stage-0063anim1.svg,ReinforcementLearning.key-stage-0063anim2.svg" class="slide-image" />

            <figcaption>
            <p    >Using V* we can rewrite π* as a <em>recursive</em> definition. <br></p><aside    >This is going to get a little complicated, so make sure to go through these steps slowly. If you get stuck, go back to the previous slide and make sure you have a good intuition for what π* and V* mean.<br></aside><p    >The optimal policy is the one that chooses the action which maximises the future reward, assuming that we follow the optimal policy. We fill in the optimal value function to get rid of the infinite sum. We’ve now defined the optimal policy in a way that depends on what the optimal policy is. While this doesn’t allow us to compute π*, it does <em>define</em> it. If someone gives us a policy, we can recognise it by checking if this equality holds.<br></p><p    >To make this easier, we take the part inside the argmax and call it Q*(<span>s</span>, <span>a</span>). We then rewrite the definitions of the optimal policy and the optimal value function in terms of Q*(<span>s</span>,<span>a</span>).<br></p><p    >How has this helped us? Q*(<span>s</span>,<span>a</span>) is a function from state-action pairs to a number expressing how good that particular pair is. If we were given Q*, we could automatically compute the optimal policy, <em>and</em> the optimal value function. And it turns out, that in many problems it’s much easier to learn the Q*-function, than it is to learn the policy directly.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-062" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-062" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0064anim0.svg" data-images="ReinforcementLearning.key-stage-0064anim0.svg,ReinforcementLearning.key-stage-0064anim1.svg" class="slide-image" />

            <figcaption>
            <p    >In order to see how the Q* function can be <em>learned</em>, we rewrite it. Earlier, we rewrote the V functions in terms of the Q function, now we plug that definition back into the Q function. We now get a recursive definition of Q*. <br></p><p    >Again, this may be a little difficult to wrap your head around. If so, think of it this way: If we were given a random Q-function, mapping state-action pairs to numbers, how could we tell whether it was actually Q*? We don’t know π* or V* so we can’t use the original definitions. But this equality must hold true for any Q function that is optimal! If we loop over all possible states and actions, and plug them into this equality, we must get the same number on both sides. <br></p><p    >Let’s try it that for a simple example.<br></p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-063" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-063" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0065anim0.svg" data-images="ReinforcementLearning.key-stage-0065anim0.svg,ReinforcementLearning.key-stage-0065anim1.svg" class="slide-image" />

            <figcaption>
            <p    >This is the two-state hoover problem again. We have states A and B, and actions left and right. The agent only gets a reward when moving from A to B. On the bottom left we see some random policy, generated by assigning random numbers to each state action pair. <br></p><p    >Did we get lucky and stumble on the optimal policy? Try it for yourself and see. (take γ = 0.9) If the equation on the right holds for all state action pairs, then this Q function is equal to the optimal Q function Q*.<br></p><p    >In theory, this allows us to find Q. We just randomly sample Q functions and check if we've found Q*.<br></p><p    ><br></p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-064" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-064" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0066anim0.svg" data-images="ReinforcementLearning.key-stage-0066anim0.svg,ReinforcementLearning.key-stage-0066anim1.svg,ReinforcementLearning.key-stage-0066anim2.svg,ReinforcementLearning.key-stage-0066anim3.svg" class="slide-image" />

            <figcaption>
            <p    >Of course, random sampling of policy functions is not an efficient search method. How do we get from a recursive definition to the value that satisfies that definition? <br></p><p    >Let's move briefly away from whole functions, and see how we might do something like this when the thing we're looking for is a <strong>single number </strong>x.<br></p><p    >Define x as the value for which x = x<sup>2</sup> - 2 holds. This is analogous to the definition above: we have one x on the left and a function of x on the right.<br></p><p    > Of course, we all learned in high school how to solve this by rewriting, but we can also solve it by <em>iteration</em>. We replace the equals sign by an arrow and write: x &lt;- x<sup>2</sup> - 2. We start with some randomly chosen value of x, compute x<sup>2</sup> - 2, and replace x by the new value. We iterate this and we end up with a functions for which the definition holds.<br></p><aside    >Note that in this example infinity also counts as a "solution," so if you pick the wrong starting state you may end up with larger and larger numbers. For other functions, there may be stable states that jump back from one point to another, or even chaotic states (see <a href="https://en.wikipedia.org/wiki/Logistic_map"><strong>https://en.wikipedia.org/wiki/Logistic_map</strong></a> for more information if you’re interested, but this is not exam material). <br></aside><p    >This is known as the <strong>iteration method</strong> for solving recurrences (recursive definitions). And this approach also works if x is a function instead of a single number.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-065">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-065" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0067.svg" class="slide-image" />

            <figcaption>
            <p    >When we apply this approach to the recursive definition of the optimal Q function, we get the Q-learning algorithm shown here. <br></p><p    >We use some policy to explore the world and we observe the consequences of taking action a in state s. Whenever we do this, we use the recursive definition of Q as an update rule: we compute on the right hand side what Q(s, a) currently is, and we compute <br></p><p    >Note that the algorithm does not tell you how to choose the action. It may be tempting to use your current policy to choose the action, but that may lead you repeat early successes with out learning much about the world. <br></p><aside    >If the environment allows, you don't even need to follow episodes. You could just jump around to random states and take random actions.<br></aside><aside    >NB:While we are learning a deterministic policy here, the function that decides which actions to take can be anything, and should contain some randomness.<br></aside><p    ><br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-066" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-066" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0068anim0.png" data-images="ReinforcementLearning.key-stage-0068anim0.png,ReinforcementLearning.key-stage-0068anim1.png,ReinforcementLearning.key-stage-0068anim10.png,ReinforcementLearning.key-stage-0068anim11.png,ReinforcementLearning.key-stage-0068anim12.png,ReinforcementLearning.key-stage-0068anim13.png,ReinforcementLearning.key-stage-0068anim14.png,ReinforcementLearning.key-stage-0068anim15.png,ReinforcementLearning.key-stage-0068anim16.png,ReinforcementLearning.key-stage-0068anim17.png,ReinforcementLearning.key-stage-0068anim18.png,ReinforcementLearning.key-stage-0068anim19.png,ReinforcementLearning.key-stage-0068anim2.png,ReinforcementLearning.key-stage-0068anim20.png,ReinforcementLearning.key-stage-0068anim3.png,ReinforcementLearning.key-stage-0068anim4.png,ReinforcementLearning.key-stage-0068anim5.png,ReinforcementLearning.key-stage-0068anim6.png,ReinforcementLearning.key-stage-0068anim7.png,ReinforcementLearning.key-stage-0068anim8.png,ReinforcementLearning.key-stage-0068anim9.png" class="slide-image" />

            <figcaption>
            <p    >To see how Q learning operates, we'll go back to the six-state environment.<br></p><p    >Imagine setting a robot in the bottom-left square (A) in the figure shown and letting it explore. The robot chooses the actions up, right, right and when it reaches the goal state (E) it gets reset to the start state. It gets +1 immediate reward for entering the goal state and 0 reward for any other action.<br></p><p    >What we see is that the Q function stays 0 for all values until the robot enters the goal state. At that point Q(<span>C</span>, <span>R</span>) was updated to value one. In the next run, Q(<span>B</span>, <span>R</span>) gets updated to 0.9. In the next run after, Q(<span>A</span>, <span>U</span>) is updated to 0.9 * 0.9. <br></p><p    >This is how Q-learning updates. In every run of the algorithm the immediate rewards from the previous runs are propagated back to their prior states.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-067">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-067" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0069.svg" class="slide-image" />

            <figcaption>
            <p    >In contrast to policy gradients, where the standard approach is to follow your current policy, Q-learning completely separates exploration used to learn the Q function and exploitation of the Q function once it’s been learned. <br></p><p    >Any policy that has a sufficient randomness will converge to us learning the same Q function, and once we’ve learned it, we can use it to explore. Epsilon greedy is still a common approach, but you can also get creative, and use , for instance, a pool of explorers from previous training runs to help you explore the current state space.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-068" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-068" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0070anim0.png" data-images="ReinforcementLearning.key-stage-0070anim0.png,ReinforcementLearning.key-stage-0070anim1.png,ReinforcementLearning.key-stage-0070anim2.png,ReinforcementLearning.key-stage-0070anim3.png" class="slide-image" />

            <figcaption>
            <p    >Here's how Q learning explores the game tree of a game of tic tac-toe. Each episode explores one path from the starting state to a leaf node where the game is finished. As the same states are visited again and again, the information about what conclusions particular states lead to is propagated from the leaves to the root until eventually, we start getting some knowledge about which actions are good in the starting state.</p><p    ></p>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-069">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-069" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0071.svg" class="slide-image" />

            <figcaption>
            <p    >The algorithm we've sketched so far requires a <strong>tabular policy</strong>. One that maps every state to the action to take in that state, or to a probability distribution over actions.<br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-070">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-070" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0072.svg" class="slide-image" />

            <figcaption>
            <p    >The main idea behind Deep Q learning is that we can take the policy network, and instead of  softmaxing the outputs and interpreting them as a distribution on the actions, we can use a linear activation, and interpret it as a prediction of the Q value. For a given input <span>s</span>, we take the output for action <span>a</span> to be an estimate of the value Q(<span>s</span>, <span>a</span>).<br></p><p    >We can then take the same output rule we used in tabular Q learning, and apply it here. On a high level, the rule states that the network produces Q(<span>s</span>, <span>a</span>) for a particular state-action pair, but what it <em>should have produced</em> is <span>r</span> + <span>γ</span> max Q(<span>s’</span>, <span>a’</span>). <br></p><p    >In tabular Q learning, we compute this value which the network should have produced, and replace it by the old value. With a neural network that is not so easy to do. But what we can do, is nudge the network a little closer to producing the value it should have produced. We just set the righ-hand-side as the target value of the network, compute a loss between what it did produce and what it should have produced (for instance the squared difference between the two) and we backpropagate the loss.<br></p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-071" class="anim">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-071" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0073anim0.png" data-images="ReinforcementLearning.key-stage-0073anim0.png,ReinforcementLearning.key-stage-0073anim1.png,ReinforcementLearning.key-stage-0073anim2.png,ReinforcementLearning.key-stage-0073anim3.png" class="slide-image" />

            <figcaption>
            <p    >Here how that might look in the tic-tac-toe example.<br></p><p    >We play a game, usually by an epsilon greedy following of our current policy. After each move we make, we observe a reward, and we compute a target value for our network. This consists of the observed reward <span>r</span>, and the discounted future reward in the new state <span>s’</span>. The first we can observe directly. In this case, it's 0 because we have not yet finished the game. The second, we can compute if we feed the new state to the policy network. We were going to this anyway, to compute the next move, so it's no extra computation. The network computes all Q values for all actions <span>a'</span> we can take in state <span>s'</span>. All we need to do is take the maximum, and use that to compute our target value.<br></p><p    >We add these together and this becomes a target value for the output node corresponding to a, the action we took. We compute the difference between this output and the output we observed (by some loss function) and we can backpropagate.<br></p><aside    >In the Atari project, Minh et al used the squared error between the output of the network and the target shown here as the loss function.<br></aside><p    >Note the difference with policy gradients: there we had to keep our intermediate values in memory until we’d observed the total reward for the episode. Here, we can immediately do an update after we’ve made our move (and the one after it). This is because we don't wait until the end of the episode to work out what the future holds. In essence, <strong>we use the Q network to predict the future for us. </strong>Then we update based on the current immediate reward, and whatever future rewards the network predicts for us. <br></p><p    >At first, this second term is just random noise, and we're only teaching the network to predict immediate rewards. However, as the network gets better at predicting immediate rewards, the second term becomes a better predictor of future rewards as well.<br></p><p    >Note the benefit of the neural network over the tabular policy. Because it can generalize over states, the future rewards don't just get better over the states it's explicitly visited. Tabular Q-Learning needs to visit the whole state graph mulrtiple times to get a complete picture. Deep Q Learning can generalize to parts of the state graph it has never visited.<br></p><aside    >Note also that the outputs of the network aren't probabilities (unlike those of the policy network we used in the policy gradients method. This is because the do not represent probabilities: they represent an estimate of the future discounted reward for taking action <span>a</span> in state <span>s</span>. This means that the Q network should <span>not</span> have a softmax activation like the policy network does.</aside><aside    ></aside>
            </figcaption>
            <span class="hint">click image for animation</span>
       </section>





       <section id="slide-072">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-072" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0074.svg" class="slide-image" />

            <figcaption>
            <p    >These slides hopefully give you an overview of the basic mechanisms of deep reinforcement learning. However, if you want to use these algorithms to do more than learn to play tic-tac-toe, You’ll need to know a lot more tricks of the trade. Reinforcement learning is one of those domains that requires a lot of experience to make it work well. <br></p><p    ><a href="http://dlvu.github.io"><strong>Our lectures in the master course deep learning</strong></a> provide more details on the extra methods you need to use in addition to the base gradient estimators like policy gradients and Q-learning.<br></p><p    ><a href="https://spinningup.openai.com/en/latest/index.html"><strong>OpenAI spinning up</strong></a> is a good website that goes through all of this information step by step and tells you what you need to know to write implementations yourself.<br></p><p    >And finally, <a href="https://gym.openai.com/"><strong>OpenAI gym</strong></a> is a nice resource that saves you the considerable effort of writing an environment yourself. You can just download many different environments and focus on writing a policy networks together with a training method.</p><p    ></p>
            </figcaption>
       </section>





       <section id="slide-073">
            <a class="slide-link" href="https://dlvu.github.io/rl#slide-073" title="Link to this slide.">link here</a>
            <img src="ReinforcementLearning.key-stage-0075.svg" class="slide-image" />

            <figcaption>
            <p    >source: <a href="https://warandpeas.com/2016/10/09/robot/"><strong>https://warandpeas.com/2016/10/09/robot/</strong></a></p><p    ><a href="https://warandpeas.com/2016/10/09/robot/"><strong></strong></a></p>
            </figcaption>
       </section>


</article>
