//! Scalar autograd engine — the backbone of microGPT.
//!
//! Each `Value` wraps a single f32 and records the computational graph
//! so that `backward()` can propagate gradients via reverse-mode autodiff.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

/// Shared, mutable handle to a `ValueInner`.
pub type Value = Rc<RefCell<ValueInner>>;

/// Core autograd node: stores data, gradient, and graph edges.
pub struct ValueInner {
    pub data: f32,
    pub grad: f32,
    /// Parent nodes in the computational graph.
    children: Vec<Value>,
    /// ∂(self) / ∂(child_i), evaluated at forward-pass values.
    local_grads: Vec<f32>,
}

impl fmt::Debug for ValueInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Value {:.4}/{:.4}>", self.data, self.grad)
    }
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// Create a leaf `Value` (no parents).
pub fn val(d: f32) -> Value {
    Rc::new(RefCell::new(ValueInner {
        data: d,
        grad: 0.0,
        children: vec![],
        local_grads: vec![],
    }))
}

/// Create a `Value` with recorded parent edges.
fn val_with(d: f32, children: Vec<Value>, local_grads: Vec<f32>) -> Value {
    debug_assert_eq!(
        children.len(),
        local_grads.len(),
        "each child needs one local gradient"
    );
    Rc::new(RefCell::new(ValueInner {
        data: d,
        grad: 0.0,
        children,
        local_grads,
    }))
}

// ---------------------------------------------------------------------------
// Primitive differentiable operations
// ---------------------------------------------------------------------------

/// Element-wise addition: c = a + b.
pub fn vadd(a: &Value, b: &Value) -> Value {
    let da = a.borrow().data;
    let db = b.borrow().data;
    // ∂c/∂a = 1, ∂c/∂b = 1
    val_with(da + db, vec![a.clone(), b.clone()], vec![1.0, 1.0])
}

/// Element-wise multiplication: c = a * b.
pub fn vmul(a: &Value, b: &Value) -> Value {
    let da = a.borrow().data;
    let db = b.borrow().data;
    // ∂c/∂a = b, ∂c/∂b = a
    val_with(da * db, vec![a.clone(), b.clone()], vec![db, da])
}

/// Power: c = v^p  (p is a constant, not tracked).
pub fn vpow(v: &Value, p: f32) -> Value {
    let d = v.borrow().data;
    // ∂c/∂v = p * v^(p-1)
    val_with(d.powf(p), vec![v.clone()], vec![p * d.powf(p - 1.0)])
}

/// Natural log: c = ln(v).
pub fn vlog(v: &Value) -> Value {
    let d = v.borrow().data;
    // ∂c/∂v = 1/v
    val_with(d.ln(), vec![v.clone()], vec![1.0 / d])
}

/// Exponential: c = exp(v).
pub fn vexp(v: &Value) -> Value {
    let d = v.borrow().data;
    let e = d.exp();
    // ∂c/∂v = exp(v)
    val_with(e, vec![v.clone()], vec![e])
}

/// ReLU: c = max(0, v).
pub fn vrelu(v: &Value) -> Value {
    let d = v.borrow().data;
    // ∂c/∂v = 1 if v > 0, else 0
    val_with(
        d.max(0.0),
        vec![v.clone()],
        vec![if d > 0.0 { 1.0 } else { 0.0 }],
    )
}

/// Negate: c = -v  (implemented as v * -1).
pub fn vneg(v: &Value) -> Value {
    vmul(v, &val(-1.0))
}

/// Subtract: c = a - b.
pub fn vsub(a: &Value, b: &Value) -> Value {
    vadd(a, &vneg(b))
}

/// Divide: c = a / b  (implemented as a * b^-1).
pub fn vdiv(a: &Value, b: &Value) -> Value {
    vmul(a, &vpow(b, -1.0))
}

/// Sum a slice of Values into one Value.
pub fn vsum(vs: &[Value]) -> Value {
    vs.iter().fold(val(0.0), |acc, v| vadd(&acc, v))
}

// ---------------------------------------------------------------------------
// Reverse-mode backpropagation
// ---------------------------------------------------------------------------

/// Topologically sort the graph rooted at `root`, then propagate gradients
/// from root back to all leaves.
///
/// Gradients accumulate (`+=`): calling `backward` twice on the same graph
/// adds the second pass on top of the first. Reset `grad` to 0 between
/// passes when that is not what you want. (The trainer rebuilds the graph
/// every step, so it never reuses nodes.)
pub fn backward(root: &Value) {
    use std::collections::HashSet;
    // Build topological order via DFS (post-order).
    let mut topo: Vec<Value> = Vec::new();
    let mut visited: HashSet<*const RefCell<ValueInner>> = HashSet::new();

    fn build(
        node: &Value,
        visited: &mut HashSet<*const RefCell<ValueInner>>,
        topo: &mut Vec<Value>,
    ) {
        let ptr = Rc::as_ptr(node);
        if !visited.insert(ptr) {
            return;
        }
        let children: Vec<Value> = node.borrow().children.clone();
        for child in &children {
            build(child, visited, topo);
        }
        topo.push(node.clone());
    }

    build(root, &mut visited, &mut topo);

    // Seed the root gradient.
    root.borrow_mut().grad = 1.0;

    // Walk in reverse topological order, accumulating gradients.
    for node in topo.iter().rev() {
        let (children, local_grads, node_grad) = {
            let n = node.borrow();
            (n.children.clone(), n.local_grads.clone(), n.grad)
        };
        for (child, &lg) in children.iter().zip(local_grads.iter()) {
            child.borrow_mut().grad += lg * node_grad;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify that d/dx(x^2) at x = 3 equals 6.
    #[test]
    fn test_grad_square() {
        let x = val(3.0);
        let y = vmul(&x, &x); // y = x * x
        backward(&y);
        // dy/dx = 2x = 6
        assert!((x.borrow().grad - 6.0).abs() < 1e-5);
    }

    /// Verify chain rule: d/dx(exp(x)) at x = 1 equals e.
    #[test]
    fn test_grad_exp() {
        let x = val(1.0);
        let y = vexp(&x);
        backward(&y);
        assert!((x.borrow().grad - 1.0_f32.exp()).abs() < 1e-5);
    }

    /// Shared nodes must accumulate gradients from every path:
    /// y = x*x + x at x = 3 gives dy/dx = 2x + 1 = 7.
    #[test]
    fn test_grad_diamond_accumulates() {
        let x = val(3.0);
        let y = vadd(&vmul(&x, &x), &x);
        backward(&y);
        assert!((x.borrow().grad - 7.0).abs() < 1e-5);
    }

    /// d/dx((x - 1) / (x + 1)) at x = 3 equals 2/(x+1)^2 = 1/8.
    #[test]
    fn test_grad_sub_div() {
        let x = val(3.0);
        let y = vdiv(&vsub(&x, &val(1.0)), &vadd(&x, &val(1.0)));
        backward(&y);
        assert!((x.borrow().grad - 0.125).abs() < 1e-5);
    }

    /// d/dx(ln(x)) at x = 2 equals 1/2; d/dx(relu) gates on sign.
    #[test]
    fn test_grad_log_relu() {
        let x = val(2.0);
        backward(&vlog(&x));
        assert!((x.borrow().grad - 0.5).abs() < 1e-5);

        let pos = val(2.0);
        backward(&vrelu(&pos));
        assert!((pos.borrow().grad - 1.0).abs() < 1e-5);

        let neg = val(-2.0);
        backward(&vrelu(&neg));
        assert!(neg.borrow().grad.abs() < 1e-5);
    }
}
