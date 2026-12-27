//! A small engine that runs recurrent networks stored in the OpenVINO "IR v10" format
//! (an XML graph plus a file of raw weights). It supports exactly the operations that
//! small speech networks need, keeps the recurrent memory between frames, and works
//! out everything that only depends on shapes once, when the network is loaded.

use std::collections::HashMap;
use std::sync::Arc;

pub type Res<T> = Result<T, String>;

#[derive(Clone, Debug)]
pub enum Data {
    F(Vec<f32>),
    I(Vec<i64>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    fn floats(shape: Vec<usize>, v: Vec<f32>) -> Self {
        Self { shape, data: Data::F(v) }
    }
    fn ints(v: Vec<i64>) -> Self {
        Self { shape: vec![v.len()], data: Data::I(v) }
    }
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
    fn f(&self) -> Res<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(v),
            Data::I(_) => Err("expected real numbers".into()),
        }
    }
    fn i(&self) -> Res<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(v),
            Data::F(_) => Err("expected whole numbers".into()),
        }
    }
    fn reshaped(&self, shape: Vec<usize>) -> Res<Tensor> {
        if shape.iter().product::<usize>() != self.len() {
            return Err(format!("cannot reshape {:?} to {:?}", self.shape, shape));
        }
        Ok(Tensor { shape, data: self.data.clone() })
    }
}

#[derive(Clone, Copy, Debug)]
enum Bin {
    Add,
    Mul,
    Div,
    Max,
}

#[derive(Debug)]
struct Masks {
    begin: Vec<bool>,
    end: Vec<bool>,
    new_axis: Vec<bool>,
    shrink: Vec<bool>,
}

#[derive(Debug)]
enum Op {
    Parameter,
    Const(Arc<Tensor>),
    Binary(Bin),
    Log,
    Sigmoid,
    PRelu,
    Clamp(f64, f64),
    MatMul { tb: bool },
    Mvn { eps: f32, inside: bool, variance: bool },
    Transpose,
    ShapeOf,
    Gather,
    Unsqueeze,
    Squeeze,
    Concat(i64),
    Broadcast,
    Reshape { special_zero: bool },
    StridedSlice(Masks),
    VariadicSplit,
    LstmCell { hidden: usize },
    Loop(Box<LoopBody>),
    Result,
}

/// A recurrent layer: a one-step body plus the wiring that carries its memory over.
#[derive(Debug)]
struct LoopBody {
    graph: Graph,
    /// (outer input number, body parameter node)
    inputs: Vec<(usize, usize)>,
    /// (outer output slot, body result node)
    outputs: Vec<(usize, usize)>,
    /// (body result node, body parameter node)
    memory: Vec<(usize, usize)>,
}

#[derive(Debug)]
struct Node {
    op: Op,
    /// (node, output slot)
    inputs: Vec<(usize, usize)>,
    slots: usize,
}

type Values = Vec<Option<Vec<Arc<Tensor>>>>;

#[derive(Debug)]
struct Graph {
    nodes: Vec<Node>,
    /// Nodes in an order where every input is ready before it is needed.
    order: Vec<usize>,
    /// Results that never change from frame to frame.
    fixed: Values,
}

pub struct Network {
    graph: Graph,
    input: usize,
    output: (usize, usize),
    in_shape: Vec<usize>,
}

/// The memory of one running copy of a network.
#[derive(Clone, Default)]
pub struct Memory(HashMap<usize, Vec<Arc<Tensor>>>);

impl Memory {
    pub fn reset(&mut self) {
        self.0.clear();
    }
}

fn parse_list<T: std::str::FromStr>(s: &str) -> Res<Vec<T>> {
    s.split(',')
        .map(|x| x.trim())
        .filter(|x| !x.is_empty())
        .map(|x| x.parse::<T>().map_err(|_| format!("bad number list '{s}'")))
        .collect()
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| c.has_tag_name(name))
}

fn attr<'a>(n: &roxmltree::Node<'a, '_>, name: &str) -> Res<&'a str> {
    n.attribute(name).ok_or_else(|| format!("missing '{name}' in the network description"))
}

fn read_const(data: &roxmltree::Node, bin: &[u8]) -> Res<Tensor> {
    let shape: Vec<usize> = parse_list(attr(data, "shape")?)?;
    let offset: usize = attr(data, "offset")?.parse().map_err(|_| "bad offset")?;
    let size: usize = attr(data, "size")?.parse().map_err(|_| "bad size")?;
    let count = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or("weights too large")?;
    let raw = offset
        .checked_add(size)
        .and_then(|end| bin.get(offset..end))
        .ok_or("the weights file is shorter than expected")?;
    let kind = attr(data, "element_type")?;
    let width = match kind {
        "f32" | "i32" => 4,
        "i64" => 8,
        _ => return Err(format!("unsupported number type '{kind}'")),
    };
    if raw.len() != count * width {
        return Err("weights do not match their shape".into());
    }
    let data = match kind {
        "f32" => Data::F(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        "i32" => Data::I(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect()),
        _ => Data::I(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
    };
    Ok(Tensor { shape, data })
}

fn flags(data: &Option<roxmltree::Node>, name: &str) -> Res<Vec<bool>> {
    let s = data.and_then(|d| d.attribute(name)).unwrap_or("");
    Ok(parse_list::<i64>(s)?.into_iter().map(|v| v != 0).collect())
}

/// Reads the `<layers>` and `<edges>` of a network or of a recurrent body.
/// Also returns the position of each layer id and the output ports of each layer.
fn read_graph(net: roxmltree::Node, bin: &[u8]) -> Res<(Graph, HashMap<String, usize>)> {
    let layers: Vec<_> = child(net, "layers").ok_or("no layers")?.children().filter(|n| n.has_tag_name("layer")).collect();
    let mut index = HashMap::new();
    let mut out_ports: Vec<Vec<&str>> = vec![];
    for (i, l) in layers.iter().enumerate() {
        index.insert(attr(l, "id")?.to_string(), i);
        out_ports.push(match child(*l, "output") {
            Some(o) => o.children().filter(|p| p.has_tag_name("port")).map(|p| attr(&p, "id")).collect::<Res<_>>()?,
            None => vec![],
        });
    }
    let mut wires: HashMap<(usize, &str), (usize, usize)> = HashMap::new();
    if let Some(edges) = child(net, "edges") {
        for e in edges.children().filter(|n| n.has_tag_name("edge")) {
            let from = *index.get(attr(&e, "from-layer")?).ok_or("edge from nowhere")?;
            let to = *index.get(attr(&e, "to-layer")?).ok_or("edge to nowhere")?;
            let port = attr(&e, "from-port")?;
            let slot = out_ports[from].iter().position(|p| *p == port).ok_or("edge from an unknown port")?;
            wires.insert((to, attr(&e, "to-port")?), (from, slot));
        }
    }
    let mut nodes = vec![];
    for (i, l) in layers.iter().enumerate() {
        let ports: Vec<&str> = match child(*l, "input") {
            Some(o) => o.children().filter(|p| p.has_tag_name("port")).map(|p| attr(&p, "id")).collect::<Res<_>>()?,
            None => vec![],
        };
        let inputs = ports.iter().map(|p| wires.get(&(i, *p)).copied().ok_or("unconnected input")).collect::<Result<Vec<_>, _>>()?;
        let data = child(*l, "data");
        let get = |name: &str| data.and_then(|d| d.attribute(name));
        let num = |name: &str| -> Res<f64> {
            get(name).ok_or_else(|| format!("missing '{name}'"))?.parse().map_err(|_| format!("bad '{name}'"))
        };
        let yes = |name: &str| matches!(get(name), Some("true") | Some("1"));
        let kind = attr(l, "type")?;
        let op = match kind {
            "Parameter" => Op::Parameter,
            "Const" => Op::Const(Arc::new(read_const(&data.ok_or("constant without data")?, bin)?)),
            "Add" => Op::Binary(Bin::Add),
            "Multiply" => Op::Binary(Bin::Mul),
            "Divide" => Op::Binary(Bin::Div),
            "Maximum" => Op::Binary(Bin::Max),
            "Log" => Op::Log,
            "Sigmoid" => Op::Sigmoid,
            "PReLU" => Op::PRelu,
            "Clamp" => Op::Clamp(num("min")?, num("max")?),
            "MatMul" if !yes("transpose_a") => Op::MatMul { tb: yes("transpose_b") },
            "MVN" => Op::Mvn {
                eps: num("eps")? as f32,
                inside: get("eps_mode").unwrap_or("").eq_ignore_ascii_case("inside_sqrt"),
                variance: yes("normalize_variance"),
            },
            "Transpose" => Op::Transpose,
            "ShapeOf" => Op::ShapeOf,
            "Gather" => Op::Gather,
            "Unsqueeze" => Op::Unsqueeze,
            "Squeeze" => Op::Squeeze,
            "Concat" => Op::Concat(num("axis")? as i64),
            "Broadcast" => Op::Broadcast,
            "Reshape" => Op::Reshape { special_zero: yes("special_zero") },
            "StridedSlice" => Op::StridedSlice(Masks {
                begin: flags(&data, "begin_mask")?,
                end: flags(&data, "end_mask")?,
                new_axis: flags(&data, "new_axis_mask")?,
                shrink: flags(&data, "shrink_axis_mask")?,
            }),
            "VariadicSplit" => Op::VariadicSplit,
            "LSTMCell" => Op::LstmCell { hidden: num("hidden_size")? as usize },
            "TensorIterator" => Op::Loop(Box::new(read_loop(l, &ports, &out_ports[i], bin)?)),
            "Result" => Op::Result,
            other => return Err(format!("this network uses an unsupported step '{other}'")),
        };
        nodes.push(Node { op, inputs, slots: out_ports[i].len().max(1) });
    }
    let order = sort(&nodes)?;
    let fixed = vec![None; nodes.len()];
    Ok((Graph { nodes, order, fixed }, index))
}

fn read_loop(l: &roxmltree::Node, in_ports: &[&str], out_ports: &[&str], bin: &[u8]) -> Res<LoopBody> {
    let (graph, index) = read_graph(child(*l, "body").ok_or("recurrent layer without a body")?, bin)?;
    let find = |n: &roxmltree::Node, a: &str| -> Res<usize> { index.get(attr(n, a)?).copied().ok_or_else(|| "bad recurrent wiring".into()) };
    let (mut inputs, mut outputs, mut memory) = (vec![], vec![], vec![]);
    for m in child(*l, "port_map").ok_or("recurrent layer without wiring")?.children().filter(|n| n.is_element()) {
        let ext = attr(&m, "external_port_id")?;
        let node = find(&m, "internal_layer_id")?;
        if m.has_tag_name("input") {
            inputs.push((in_ports.iter().position(|p| *p == ext).ok_or("bad recurrent wiring")?, node));
        } else {
            outputs.push((out_ports.iter().position(|p| *p == ext).ok_or("bad recurrent wiring")?, node));
        }
    }
    if let Some(b) = child(*l, "back_edges") {
        for e in b.children().filter(|n| n.is_element()) {
            memory.push((find(&e, "from-layer")?, find(&e, "to-layer")?));
        }
    }
    Ok(LoopBody { graph, inputs, outputs, memory })
}

fn sort(nodes: &[Node]) -> Res<Vec<usize>> {
    let mut state = vec![0u8; nodes.len()];
    let mut order = vec![];
    for start in 0..nodes.len() {
        let mut stack = vec![(start, 0usize)];
        while let Some((n, k)) = stack.pop() {
            if k == 0 {
                if state[n] == 2 {
                    continue;
                }
                state[n] = 1;
            }
            if let Some(&(src, _)) = nodes[n].inputs.get(k) {
                stack.push((n, k + 1));
                match state[src] {
                    0 => stack.push((src, 0)),
                    1 => return Err("the network description loops back on itself".into()),
                    _ => {}
                }
            } else {
                state[n] = 2;
                order.push(n);
            }
        }
    }
    Ok(order)
}

impl Graph {
    fn run(&self, given: &[(usize, Arc<Tensor>)], memory: &mut Memory) -> Res<Values> {
        let mut vals: Values = vec![None; self.nodes.len()];
        for (n, t) in given {
            vals[*n] = Some(vec![t.clone()]);
        }
        for &n in &self.order {
            if vals[n].is_some() || self.fixed[n].is_some() {
                continue;
            }
            let node = &self.nodes[n];
            let ins = node
                .inputs
                .iter()
                .map(|&(s, slot)| {
                    vals[s].as_ref().or(self.fixed[s].as_ref()).and_then(|v| v.get(slot)).ok_or("a step ran before its input")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let out = match &node.op {
                Op::Const(t) => vec![t.clone()],
                Op::Loop(b) => b.step(n, node.slots, &ins, memory)?,
                Op::Parameter => return Err("the network needs an input that was not given".into()),
                op => eval(op, &ins)?.into_iter().map(Arc::new).collect(),
            };
            vals[n] = Some(out);
        }
        Ok(vals)
    }

    /// Runs everything once and keeps every result that cannot change between frames.
    fn settle(&mut self, given: &[(usize, Arc<Tensor>)], wanted: usize) -> Res<()> {
        let vals = self.run(given, &mut Memory::default())?;
        let mut still = vec![false; self.nodes.len()];
        for &n in &self.order {
            let node = &self.nodes[n];
            still[n] = match node.op {
                Op::Const(_) | Op::ShapeOf => true,
                Op::Parameter | Op::Loop(_) => false,
                _ => node.inputs.iter().all(|&(s, _)| still[s]),
            };
        }
        // Only keep steps that lead to the wanted result.
        let mut needed = vec![false; self.nodes.len()];
        let mut todo = vec![wanted];
        while let Some(n) = todo.pop() {
            if !std::mem::replace(&mut needed[n], true) && !still[n] {
                todo.extend(self.nodes[n].inputs.iter().map(|x| x.0));
            }
        }
        for (n, v) in vals.into_iter().enumerate() {
            if still[n] && needed[n] {
                self.fixed[n] = v;
            }
        }
        self.order.retain(|&n| needed[n] && !still[n]);
        Ok(())
    }
}

impl LoopBody {
    fn step(&self, id: usize, slots: usize, ins: &[&Arc<Tensor>], memory: &mut Memory) -> Res<Vec<Arc<Tensor>>> {
        let mut given: Vec<(usize, Arc<Tensor>)> = vec![];
        let kept = memory.0.get(&id);
        for &(outer, param) in &self.inputs {
            let from_memory = self.memory.iter().position(|m| m.1 == param).and_then(|k| kept.map(|v| v[k].clone()));
            given.push((param, from_memory.unwrap_or(ins.get(outer).copied().ok_or("bad recurrent wiring")?.clone())));
        }
        let vals = self.graph.run(&given, &mut Memory::default())?;
        let value = |n: usize| -> Res<Arc<Tensor>> { Ok(vals[n].as_ref().ok_or("missing recurrent result")?[0].clone()) };
        let mut out: Vec<Option<Arc<Tensor>>> = vec![None; slots];
        for &(slot, node) in &self.outputs {
            out[slot] = Some(value(node)?);
        }
        let next = self.memory.iter().map(|m| value(m.0)).collect::<Res<Vec<_>>>()?;
        memory.0.insert(id, next);
        out.into_iter().map(|t| t.ok_or_else(|| "missing recurrent output".into())).collect()
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Res<Vec<usize>> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| {
            let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
            let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
            match (x, y) {
                _ if x == y => Ok(x),
                (1, _) => Ok(y),
                (_, 1) => Ok(x),
                _ => Err(format!("shapes {a:?} and {b:?} do not fit together")),
            }
        })
        .collect()
}

/// For every element of `out`, the position of the matching element of `shape`.
fn broadcast_index(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let st = strides(shape);
    let os = strides(out);
    let lead = out.len() - shape.len();
    (0..out.iter().product())
        .map(|k| (0..shape.len()).map(|d| if shape[d] == 1 { 0 } else { k / os[d + lead] % out[d + lead] * st[d] }).sum())
        .collect()
}

fn binary<T: Copy>(a: &Tensor, b: &Tensor, x: &[T], y: &[T], shape: &[usize], f: impl Fn(T, T) -> T) -> Vec<T> {
    let n: usize = shape.iter().product();
    if x.len() == n && y.len() == n {
        x.iter().zip(y).map(|(&p, &q)| f(p, q)).collect()
    } else if y.len() == 1 && x.len() == n {
        x.iter().map(|&p| f(p, y[0])).collect()
    } else if x.len() == 1 && y.len() == n {
        y.iter().map(|&q| f(x[0], q)).collect()
    } else {
        let (i, j) = (broadcast_index(&a.shape, shape), broadcast_index(&b.shape, shape));
        i.iter().zip(&j).map(|(&i, &j)| f(x[i], y[j])).collect()
    }
}

fn axis_of(a: i64, rank: usize) -> Res<usize> {
    let v = if a < 0 { a + rank as i64 } else { a };
    if (0..rank as i64).contains(&v) {
        Ok(v as usize)
    } else {
        Err("axis out of range".into())
    }
}

/// Picks elements along a list of source positions.
fn pick(t: &Tensor, at: impl Iterator<Item = usize>, shape: Vec<usize>) -> Tensor {
    let data = match &t.data {
        Data::F(v) => Data::F(at.map(|i| v[i]).collect()),
        Data::I(v) => Data::I(at.map(|i| v[i]).collect()),
    };
    Tensor { shape, data }
}

fn slice_axis(t: &Tensor, axis: usize, from: usize, len: usize) -> Tensor {
    let st = strides(&t.shape);
    let mut shape = t.shape.clone();
    shape[axis] = len;
    let os = strides(&shape);
    let n: usize = shape.iter().product();
    pick(t, (0..n).map(|k| (0..shape.len()).map(|d| (k / os[d] % shape[d] + if d == axis { from } else { 0 }) * st[d]).sum()), shape.clone())
}

fn eval(op: &Op, x: &[&Arc<Tensor>]) -> Res<Vec<Tensor>> {
    let arg = |i: usize| -> Res<&Tensor> { x.get(i).map(|t| t.as_ref()).ok_or_else(|| "missing input".to_string()) };
    let a = arg(0)?;
    let one = |t: Tensor| Ok(vec![t]);
    match op {
        Op::Binary(kind) => {
            let b = arg(1)?;
            let shape = broadcast_shape(&a.shape, &b.shape)?;
            let data = match (&a.data, &b.data) {
                (Data::F(p), Data::F(q)) => Data::F(match kind {
                    Bin::Add => binary(a, b, p, q, &shape, |u, v| u + v),
                    Bin::Mul => binary(a, b, p, q, &shape, |u, v| u * v),
                    Bin::Div => binary(a, b, p, q, &shape, |u, v| u / v),
                    Bin::Max => binary(a, b, p, q, &shape, f32::max),
                }),
                (Data::I(p), Data::I(q)) => {
                    if matches!(kind, Bin::Div) && q.contains(&0) {
                        return Err("division by zero".into());
                    }
                    Data::I(match kind {
                        Bin::Add => binary(a, b, p, q, &shape, |u, v| u.wrapping_add(v)),
                        Bin::Mul => binary(a, b, p, q, &shape, |u, v| u.wrapping_mul(v)),
                        Bin::Div => binary(a, b, p, q, &shape, |u, v| u.wrapping_div_euclid(v)),
                        Bin::Max => binary(a, b, p, q, &shape, |u, v| u.max(v)),
                    })
                }
                _ => return Err("mixed number types".into()),
            };
            one(Tensor { shape, data })
        }
        Op::Log => one(Tensor::floats(a.shape.clone(), a.f()?.iter().map(|v| v.ln()).collect())),
        Op::Sigmoid => one(Tensor::floats(a.shape.clone(), a.f()?.iter().map(|&v| sigmoid(v)).collect())),
        Op::PRelu => {
            let s = arg(1)?.f()?;
            if s.len() != 1 {
                return Err("only a single leak value is supported".into());
            }
            one(Tensor::floats(a.shape.clone(), a.f()?.iter().map(|&v| if v < 0.0 { v * s[0] } else { v }).collect()))
        }
        Op::Clamp(lo, hi) => one(Tensor {
            shape: a.shape.clone(),
            data: match &a.data {
                Data::F(v) => Data::F(v.iter().map(|&p| p.max(*lo as f32).min(*hi as f32)).collect()),
                Data::I(v) => Data::I(v.iter().map(|&p| p.max(*lo as i64).min(*hi as i64)).collect()),
            },
        }),
        Op::MatMul { tb } => {
            let b = arg(1)?;
            let n = *a.shape.last().ok_or("empty matrix")?;
            if !tb || b.shape.len() != 2 || b.shape[1] != n || a.len() != n {
                return Err("unsupported matrix product".into());
            }
            let mut out = vec![0.0; b.shape[0]];
            add_product(b.f()?, n, a.f()?, &mut out);
            let mut shape = a.shape.clone();
            *shape.last_mut().unwrap() = b.shape[0];
            one(Tensor::floats(shape, out))
        }
        Op::Mvn { eps, inside, variance } => {
            let n = *a.shape.last().ok_or("empty input")?;
            let ax = arg(1)?.i()?;
            if ax.len() != 1 || axis_of(ax[0], a.shape.len())? != a.shape.len() - 1 {
                return Err("unsupported normalisation axis".into());
            }
            let mut v = a.f()?.to_vec();
            for row in v.chunks_exact_mut(n) {
                let mean = (row.iter().map(|&p| p as f64).sum::<f64>() / n as f64) as f32;
                row.iter_mut().for_each(|p| *p -= mean);
                if *variance {
                    let var = (row.iter().map(|&p| (p as f64).powi(2)).sum::<f64>() / n as f64) as f32;
                    let d = if *inside { (var + eps).sqrt() } else { var.sqrt() + eps };
                    row.iter_mut().for_each(|p| *p /= d);
                }
            }
            one(Tensor::floats(a.shape.clone(), v))
        }
        Op::Transpose => {
            let r = a.shape.len();
            let perm: Vec<usize> = arg(1)?.i()?.iter().map(|&p| axis_of(p, r)).collect::<Res<_>>()?;
            if perm.len() != r {
                return Err("bad transpose".into());
            }
            let shape: Vec<usize> = perm.iter().map(|&p| a.shape[p]).collect();
            let moved: Vec<usize> = perm.iter().copied().filter(|&p| a.shape[p] != 1).collect();
            if moved.windows(2).all(|w| w[0] < w[1]) {
                return one(a.reshaped(shape)?); // only axes of length 1 move
            }
            let (st, os) = (strides(&a.shape), strides(&shape));
            let n = a.len();
            one(pick(a, (0..n).map(|k| (0..r).map(|d| k / os[d] % shape[d] * st[perm[d]]).sum()), shape.clone()))
        }
        Op::ShapeOf => one(Tensor::ints(a.shape.iter().map(|&d| d as i64).collect())),
        Op::Gather => {
            let at = arg(1)?;
            if a.shape.len() != 1 || arg(2)?.i()?.first() != Some(&0) {
                return Err("unsupported gather".into());
            }
            let idx: Vec<usize> = at.i()?.iter().map(|&i| axis_of(i, a.shape[0])).collect::<Res<_>>()?;
            one(pick(a, idx.into_iter(), at.shape.clone()))
        }
        Op::Unsqueeze => {
            let ax = arg(1)?.i()?;
            let r = a.shape.len() + ax.len();
            let mut ax: Vec<usize> = ax.iter().map(|&p| axis_of(p, r)).collect::<Res<_>>()?;
            ax.sort();
            let mut shape = a.shape.clone();
            for p in ax {
                shape.insert(p, 1);
            }
            one(a.reshaped(shape)?)
        }
        Op::Squeeze => {
            let ax: Vec<usize> = arg(1)?.i()?.iter().map(|&p| axis_of(p, a.shape.len())).collect::<Res<_>>()?;
            one(a.reshaped(a.shape.iter().enumerate().filter(|(d, _)| !ax.contains(d)).map(|(_, &n)| n).collect())?)
        }
        Op::Concat(ax) => {
            let ax = axis_of(*ax, a.shape.len())?;
            let mut shape = a.shape.clone();
            shape[ax] = 0;
            for t in x {
                if t.shape.len() != shape.len() || (0..shape.len()).any(|d| d != ax && t.shape[d] != a.shape[d]) {
                    return Err("pieces do not fit together".into());
                }
                shape[ax] += t.shape[ax];
            }
            let outer: usize = a.shape[..ax].iter().product();
            let inner: usize = a.shape[ax + 1..].iter().product();
            fn join<T: Copy>(parts: &[(&[T], usize)], outer: usize) -> Vec<T> {
                (0..outer).flat_map(|o| parts.iter().flat_map(move |(v, n)| v[o * n..(o + 1) * n].iter().copied())).collect()
            }
            let data = if matches!(a.data, Data::F(_)) {
                Data::F(join(&x.iter().map(|t| Ok((t.f()?, t.shape[ax] * inner))).collect::<Res<Vec<_>>>()?, outer))
            } else {
                Data::I(join(&x.iter().map(|t| Ok((t.i()?, t.shape[ax] * inner))).collect::<Res<Vec<_>>>()?, outer))
            };
            one(Tensor { shape, data })
        }
        Op::Broadcast => {
            let to: Vec<usize> = arg(1)?.i()?.iter().map(|&d| d.max(0) as usize).collect();
            let shape = broadcast_shape(&a.shape, &to)?;
            one(pick(a, broadcast_index(&a.shape, &shape).into_iter(), shape.clone()))
        }
        Op::Reshape { special_zero } => {
            let want = arg(1)?.i()?;
            let mut shape = vec![];
            let mut free = None;
            for (d, &w) in want.iter().enumerate() {
                shape.push(match w {
                    -1 => {
                        free = Some(d);
                        1
                    }
                    0 if *special_zero => *a.shape.get(d).ok_or("bad reshape")?,
                    w if w >= 0 => w as usize,
                    _ => return Err("bad reshape".into()),
                });
            }
            if let Some(d) = free {
                shape[d] = a.len() / shape.iter().product::<usize>().max(1);
            }
            one(a.reshaped(shape)?)
        }
        Op::StridedSlice(m) => {
            let on = |v: &Vec<bool>, d: usize| v.get(d).copied().unwrap_or(false);
            if m.new_axis.iter().any(|&b| b) {
                return Err("unsupported slice".into());
            }
            let (b, e) = (arg(1)?.i()?, arg(2)?.i()?);
            if x.len() > 3 && arg(3)?.i()?.iter().any(|&s| s != 1) {
                return Err("unsupported slice step".into());
            }
            let mut t = a.clone();
            let mut shape = vec![];
            for d in 0..a.shape.len() {
                let n = a.shape[d] as i64;
                let fix = |v: i64| (if v < 0 { v + n } else { v }).clamp(0, n);
                let from = if d < b.len() && !on(&m.begin, d) { fix(b[d]) } else { 0 };
                let mut to = if d < e.len() && !on(&m.end, d) { fix(e[d]) } else { n };
                // In this format a mask of 1 means "ignore the given limit".
                if on(&m.shrink, d) {
                    to = (from + 1).min(n);
                } else {
                    shape.push((to - from).max(0) as usize);
                }
                if from != 0 || to != n {
                    t = slice_axis(&t, d, from as usize, (to - from).max(0) as usize);
                }
            }
            one(t.reshaped(shape)?)
        }
        Op::VariadicSplit => {
            let ax = axis_of(*arg(1)?.i()?.first().ok_or("bad split")?, a.shape.len())?;
            let sizes = arg(2)?.i()?;
            let known: i64 = sizes.iter().filter(|&&s| s >= 0).sum();
            let mut from = 0;
            sizes
                .iter()
                .map(|&s| {
                    let len = if s < 0 { a.shape[ax] as i64 - known } else { s };
                    if len < 0 || from + len as usize > a.shape[ax] {
                        return Err("bad split".to_string());
                    }
                    let t = slice_axis(a, ax, from, len as usize);
                    from += len as usize;
                    Ok(t)
                })
                .collect()
        }
        Op::LstmCell { hidden } => {
            let (h0, c0, w, r, b) = (arg(1)?.f()?, arg(2)?.f()?, arg(3)?, arg(4)?.f()?, arg(5)?.f()?);
            let (h, input) = (*hidden, a.f()?);
            let n = input.len();
            if h0.len() != h || c0.len() != h || w.shape != [4 * h, n] || r.len() != 4 * h * h || b.len() != 4 * h {
                return Err("recurrent layer has unexpected sizes".into());
            }
            // Four gates in the order: forget, input, candidate, output.
            let mut g = b.to_vec();
            add_product(w.f()?, n, input, &mut g);
            add_product(r, h, h0, &mut g);
            let mut hidden = vec![0.0f32; h];
            let mut cell = vec![0.0f32; h];
            for k in 0..h {
                let c = sigmoid(g[k]) * c0[k] + sigmoid(g[h + k]) * g[2 * h + k].tanh();
                cell[k] = c;
                hidden[k] = sigmoid(g[3 * h + k]) * c.tanh();
            }
            Ok(vec![Tensor::floats(vec![1, h], hidden), Tensor::floats(vec![1, h], cell)])
        }
        Op::Result => one(a.clone()),
        Op::Parameter | Op::Const(_) | Op::Loop(_) => Err("internal error".into()),
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// out[r] += matrix row r · x, for a matrix stored row after row.
fn add_product(m: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(x.len() == cols && m.len() == cols * out.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the processor supports these instructions and the sizes were checked above.
        unsafe { add_product_avx2(m, cols, x, out) };
        return;
    }
    for (row, o) in m.chunks_exact(cols).zip(out) {
        let mut acc = [0.0f32; 8];
        for (p, q) in row.chunks(8).zip(x.chunks(8)) {
            for (k, (u, v)) in p.iter().zip(q).enumerate() {
                acc[k] += u * v;
            }
        }
        *o += acc.iter().sum::<f32>();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_product_avx2(m: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let whole = cols / 8 * 8;
    for (r, o) in out.iter_mut().enumerate() {
        let row = m.as_ptr().add(r * cols);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut k = 0;
        while k + 32 <= cols {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(k + 8 * j)), _mm256_loadu_ps(x.as_ptr().add(k + 8 * j)), *a);
            }
            k += 32;
        }
        while k < whole {
            acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(k)), _mm256_loadu_ps(x.as_ptr().add(k)), acc[0]);
            k += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), s);
        let mut sum: f32 = lanes.iter().sum();
        while k < cols {
            sum += *row.add(k) * x[k];
            k += 1;
        }
        *o += sum;
    }
}

impl Network {
    pub fn load(xml: &str, bin: &[u8]) -> Res<Self> {
        let doc = roxmltree::Document::parse(xml).map_err(|e| format!("cannot read the network description: {e}"))?;
        let (mut graph, _) = read_graph(doc.root_element(), bin)?;
        let input = graph.nodes.iter().position(|n| matches!(n.op, Op::Parameter)).ok_or("the network has no input")?;
        // The answer is the squashed (0..1) output; the other outputs only expose the memory.
        let output = graph
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Result))
            .map(|n| n.inputs[0])
            .find(|&(s, _)| matches!(graph.nodes[s].op, Op::Sigmoid))
            .ok_or("the network has no recognisable answer")?;
        let shape_text = doc
            .descendants()
            .find(|n| n.has_tag_name("layer") && n.attribute("type") == Some("Parameter"))
            .and_then(|n| child(n, "data"))
            .and_then(|d| d.attribute("shape"))
            .ok_or("the network input has no shape")?;
        let in_shape: Vec<usize> = parse_list(shape_text)?;
        let probe = Arc::new(Tensor::floats(in_shape.clone(), vec![0.5; in_shape.iter().product()]));
        graph.settle(&[(input, probe)], output.0)?;
        Ok(Self { graph, input, output, in_shape })
    }

    pub fn input_len(&self) -> usize {
        self.in_shape.iter().product()
    }

    /// Runs one frame. `memory` carries the network's history from call to call.
    pub fn run(&self, input: &[f32], memory: &mut Memory, out: &mut [f32]) -> Res<()> {
        if input.len() != self.input_len() {
            return Err("wrong input size".into());
        }
        let t = Arc::new(Tensor::floats(self.in_shape.clone(), input.to_vec()));
        let vals = self.graph.run(&[(self.input, t)], memory)?;
        let v = vals[self.output.0].as_ref().ok_or("no answer")?[self.output.1].f()?;
        if v.len() != out.len() {
            return Err("wrong output size".into());
        }
        out.copy_from_slice(v);
        Ok(())
    }
}
