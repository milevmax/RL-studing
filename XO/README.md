Я практикуюсь у reinforcement learning і реалізую модифіковані хрестики-нулики через tabular Q-learning self-play.

Гра: поле 4x4, X кодується як 1, O кодується як -1, порожня клітинка як 0. X завжди ходить першим. Гравці ходять по черзі. Перемагає той, хто першим збере 3 в ряд: горизонтально, вертикально або по діагоналі. Якщо дошка заповнена і переможця немає — нічия. Функція check_is_terminal(board_state, WIN_PATTERNS) повертає 1, якщо виграв X, -1, якщо виграв O, 0, якщо нічия, і None, якщо гра ще триває.

Я використовую алгоритм Sutton & Barto “Q-learning: Off-policy TD Control”. Основний update:

Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max_a Q(s_next, a) - Q(s, a))

Якщо стан terminal, то bootstrap-частини бути не має, тобто:

Q(s, a) <- Q(s, a) + alpha * (reward - Q(s, a))

У мене є дві Q-таблиці: Q_s_a_X для X і Q_s_a_0 для O. Ключ у Q-таблиці має формат (layer_indx, state_indx, action), де layer_indx — номер шару, state_indx — індекс стану всередині POSSIBLE_NONTERMINAL_STATES_LAYERS[layer_indx], action — клітинка, куди робиться хід, зазвичай tuple (row, col).

POSSIBLE_NONTERMINAL_STATES_LAYERS — це список шарів не terminal-станів. Нульовий шар містить порожню дошку, перший — стани після першого ходу X, другий — після ходів X і O, і так далі. Для отримання індексу стану використовується get_index_by_state(layer_indx, board_state).

Policy вибирає дію через epsilon-greedy: policy(layer_indx, state_indx, q_table, epsilon). Якщо epsilon=0, це greedy action, який потрібен для Q-learning target. Саме тому алгоритм off-policy: поведінкова policy може бути epsilon-greedy, але target використовує greedy/max дію.

Оскільки це self-play у двогравцевій грі, я використовую macro-step логіку. Для кожного гравця його transition фактично виглядає як: мій стан -> мій хід -> відповідь суперника -> мій наступний стан. Тому після ходу поточного гравця, якщо гра не закінчилась, можна оновити попередній хід іншого гравця через Q-learning target. Поточний хід буде оновлений після відповіді суперника або одразу, якщо поточний гравець виграв/стався draw.

Rewards: win = +1, lose = -1, draw = 0, non-terminal reward = 0. Якщо поточний гравець виграв, його поточний Q-key треба оновити reward_win, а попередній Q-key суперника — reward_lose. Якщо сталася нічия, обидва останні релевантні Q-key треба оновити reward_draw. Якщо гра продовжується, треба оновити попередній хід гравця, який чекав, через reward_draw + gamma * max Q(next_state, a).

Важливі правила коректності:
1. Terminal states не повинні bootstrap-итись.
2. Draw треба обробляти як terminal state.
3. Win-update має бути alpha * (reward_win - Q[key]), не alpha * (reward_win + Q[key]).
4. Перед ходом треба перевіряти, що action legal: board_state[action] == 0.
5. Не треба переписувати всю архітектуру без потреби. Треба зберегти мої структури: POSSIBLE_NONTERMINAL_STATES_LAYERS, Q_s_a_X, Q_s_a_0, ключі (layer_indx, state_indx, action), get_index_by_state, check_is_terminal, policy.
6. Якщо додаєш training/evaluation utilities, бажано додати progress bar через tqdm і demo game printing.

Моя мета — навчити обидві сторони через self-play і отримати приблизно оптимальні Q(s,a) та greedy policies для X і O. Я розумію, що для точного розв’язку гри краще minimax/dynamic programming, але тут мета — практика Q-learning off-policy TD control.

Модифікація гри: через те, що так сторона що ходить перша (X) має перевагу, я хочу додати новий аспект геймплею: Той хто має перевагу першого ходу, на початку гри це X має ймовірність p=1/(кількість свободних клітин) при своєму ході не зробити його і таким чином перевагу хода забирає інша сторона і тоді вже вона на собі має цей "дебаф".